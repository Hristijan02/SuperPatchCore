# Based on PatchCore (github.com/amazon-science/patchcore-inspection, src/patchcore/common.py and
# src/patchcore/patchcore.py:PatchMaker), Copyright Amazon.com, Inc. or its affiliates, Apache-2.0.
# Modified for SuperPatchCore: unused classes and options removed; the kept code computes the same values.
"""Feature extraction pieces shared by U, F and W: backbone hooks, 3x3 patch aggregation,
the 1024-d projection, exact faiss kNN search and the score-map upsampling."""
import copy

import faiss
import numpy as np
import scipy.ndimage as ndimage
import torch
import torch.nn.functional as F


class FaissNN:
    """Exact L2 nearest-neighbour search (faiss IndexFlatL2). Distances are SQUARED L2."""

    def __init__(self, on_gpu=True, num_workers=8):
        faiss.omp_set_num_threads(num_workers)
        self.on_gpu = on_gpu
        self.search_index = None

    def _create_index(self, dimension):
        if self.on_gpu:
            return faiss.GpuIndexFlatL2(faiss.StandardGpuResources(), dimension, faiss.GpuIndexFlatConfig())
        return faiss.IndexFlatL2(dimension)

    def fit(self, features):
        if self.search_index:
            self.search_index.reset()
        self.search_index = self._create_index(features.shape[-1])
        self.search_index.add(features)

    def run(self, n_nearest_neighbours, query_features):
        """-> (distances [N, k], indices [N, k])"""
        return self.search_index.search(query_features, n_nearest_neighbours)


class PatchMaker:
    """Unfolds a feature map into overlapping patchsize x patchsize neighbourhoods (stride 1)."""

    def __init__(self, patchsize, stride=1):
        self.patchsize = patchsize
        self.stride = stride

    def patchify(self, features):
        """[B, C, H, W] -> ([B, H*W, C, p, p], (H, W))"""
        padding = int((self.patchsize - 1) / 2)
        unfolder = torch.nn.Unfold(kernel_size=self.patchsize, stride=self.stride, padding=padding, dilation=1)
        unfolded = unfolder(features)
        n_patches = [int((s + 2 * padding - (self.patchsize - 1) - 1) / self.stride + 1) for s in features.shape[-2:]]
        unfolded = unfolded.reshape(*features.shape[:2], self.patchsize, self.patchsize, -1)
        return unfolded.permute(0, 4, 1, 2, 3), n_patches

    @staticmethod
    def unpatch_scores(x, batchsize):
        return x.reshape(batchsize, -1, *x.shape[1:])

    @staticmethod
    def score(x):
        """Image score = max over the patch scores."""
        x = torch.from_numpy(x)
        while x.ndim > 1:
            x = torch.max(x, dim=-1).values
        return x.numpy()


class MeanMapper(torch.nn.Module):
    """Adaptive average pooling of a flattened neighbourhood to a fixed dimension."""

    def __init__(self, preprocessing_dim):
        super().__init__()
        self.preprocessing_dim = preprocessing_dim

    def forward(self, features):
        features = features.reshape(len(features), 1, -1)
        return F.adaptive_avg_pool1d(features, self.preprocessing_dim).squeeze(1)


class Preprocessing(torch.nn.Module):
    """Each layer's 3x3 neighbourhood -> pretrain_embed_dimension (1024)."""

    def __init__(self, input_dims, output_dim):
        super().__init__()
        self.output_dim = output_dim
        self.preprocessing_modules = torch.nn.ModuleList([MeanMapper(output_dim) for _ in input_dims])

    def forward(self, features):
        return torch.stack([m(f) for m, f in zip(self.preprocessing_modules, features)], dim=1)


class Aggregator(torch.nn.Module):
    """Merges the layers: [N, n_layers, 1024] -> [N, target_dim] by adaptive average pooling."""

    def __init__(self, target_dim):
        super().__init__()
        self.target_dim = target_dim

    def forward(self, features):
        features = features.reshape(len(features), 1, -1)
        features = F.adaptive_avg_pool1d(features, self.target_dim)
        return features.reshape(len(features), -1)


class RescaleSegmentor:
    """Patch-score grid -> anomaly map: bilinear upsampling to the input size, Gaussian sigma 4."""

    def __init__(self, device, target_size):
        self.device = device
        self.target_size = target_size
        self.smoothing = 4

    def convert_to_segmentation(self, patch_scores):
        with torch.no_grad():
            if isinstance(patch_scores, np.ndarray):
                patch_scores = torch.from_numpy(patch_scores)
            scores = patch_scores.to(self.device).unsqueeze(1)
            scores = F.interpolate(scores, size=self.target_size, mode="bilinear", align_corners=False)
            patch_scores = scores.squeeze(1).cpu().numpy()
        return [ndimage.gaussian_filter(s, sigma=self.smoothing) for s in patch_scores]


class LastLayerToExtractReachedException(Exception):
    pass


class ForwardHook:
    def __init__(self, hook_dict, layer_name, last_layer_to_extract):
        self.hook_dict = hook_dict
        self.layer_name = layer_name
        self.raise_exception_to_break = copy.deepcopy(layer_name == last_layer_to_extract)

    def __call__(self, module, input, output):
        self.hook_dict[self.layer_name] = output
        if self.raise_exception_to_break:
            raise LastLayerToExtractReachedException()


class NetworkFeatureAggregator(torch.nn.Module):
    """Runs the frozen backbone up to the last requested layer and returns the hooked outputs."""

    def __init__(self, backbone, layers_to_extract_from, device):
        super().__init__()
        self.layers_to_extract_from = layers_to_extract_from
        self.backbone = backbone
        self.device = device
        if not hasattr(backbone, "hook_handles"):
            self.backbone.hook_handles = []
        for handle in self.backbone.hook_handles:
            handle.remove()
        self.outputs = {}
        for extract_layer in layers_to_extract_from:
            hook = ForwardHook(self.outputs, extract_layer, layers_to_extract_from[-1])
            network_layer = backbone.__dict__["_modules"][extract_layer]
            if isinstance(network_layer, torch.nn.Sequential):
                self.backbone.hook_handles.append(network_layer[-1].register_forward_hook(hook))
            else:
                self.backbone.hook_handles.append(network_layer.register_forward_hook(hook))
        self.to(self.device)

    def forward(self, images):
        self.outputs.clear()
        with torch.no_grad():
            try:
                _ = self.backbone(images)
            except LastLayerToExtractReachedException:
                pass
        return self.outputs

    def feature_dimensions(self, input_shape):
        _input = torch.ones([1] + list(input_shape)).to(self.device)
        _output = self(_input)
        return [_output[layer].shape[1] for layer in self.layers_to_extract_from]
