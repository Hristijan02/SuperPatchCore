# Based on PatchCore (github.com/amazon-science/patchcore-inspection, src/patchcore/patchcore.py),
# Copyright Amazon.com, Inc. or its affiliates, Apache-2.0.
# Modified for SuperPatchCore: the F and W memory banks and scorers were added (fit_F, fit_W),
# options not used by the method were removed.
"""SuperPatchCore: PatchCore with a second, anomaly memory bank.

  U  unsupervised       (normal images only)  normal bank -> 1-NN distance        = PatchCore
  F  fully supervised   (pixel masks)         + anomaly bank of the masked patches  -> d_N / d_A * sigmoid(gate)
  W  weakly supervised  (image labels only)   + MIL adapter phi, anomaly bank of outlier patches of defect images
                                                                                    -> d_N / d_A in phi-space

Image score = max over the patch scores; the anomaly map is the same patch score, upsampled.
"""
import logging

import numpy as np
import torch
import torch.nn.functional as F
import tqdm

from superpatchcore import adapter, common, sampler, scorers

LOGGER = logging.getLogger(__name__)


class SuperPatchCore(torch.nn.Module):
    def __init__(
        self,
        backbone,
        layers_to_extract_from,
        input_shape,
        device,
        mode,                      # "U" unsupervised | "F" fully supervised | "W" weakly supervised
        k_normal,                  # k_N (U: neighbours searched, only the nearest is used)
        k_anomaly=None,            # k_A (F, W)
        anomaly_coreset=None,      # anomaly-bank coreset fraction (F, W)
        seed=0,                    # W: MIL adapter seed (= run seed)
        normal_coreset=0.1,
        patchsize=3,
        embed_dimension=1024,
    ):
        super().__init__()
        assert mode in ("U", "F", "W"), mode
        self.mode = mode
        self.device = device
        self.backbone = backbone.to(device)
        self.layers_to_extract_from = layers_to_extract_from
        self.input_shape = input_shape
        self.k_normal = k_normal
        self.k_anomaly = k_anomaly
        self.anomaly_coreset = anomaly_coreset
        self.seed = seed
        self.patch_maker = common.PatchMaker(patchsize, stride=1)

        self.forward_modules = torch.nn.ModuleDict({})
        feature_aggregator = common.NetworkFeatureAggregator(self.backbone, layers_to_extract_from, device)
        feature_dimensions = feature_aggregator.feature_dimensions(input_shape)
        self.forward_modules["feature_aggregator"] = feature_aggregator
        self.forward_modules["preprocessing"] = common.Preprocessing(feature_dimensions, embed_dimension)
        aggregator = common.Aggregator(target_dim=embed_dimension)
        _ = aggregator.to(device)
        self.forward_modules["preadapt_aggregator"] = aggregator

        self.featuresampler = sampler.ApproximateGreedyCoresetSampler(normal_coreset, device)
        self.anomaly_segmentor = common.RescaleSegmentor(device=device, target_size=input_shape[-2:])
        self.scorer = None
        self.adapter_model = None

    # ------------------------------------------------------------------ features
    def _embed(self, images):
        """[B, 3, H, W] -> (numpy [B*h*w, 1024] locally aware patch features, (h, w))"""
        _ = self.forward_modules["feature_aggregator"].eval()
        with torch.no_grad():
            features = self.forward_modules["feature_aggregator"](images)
        features = [features[layer] for layer in self.layers_to_extract_from]
        features = [self.patch_maker.patchify(x) for x in features]
        patch_shapes = [x[1] for x in features]
        features = [x[0] for x in features]
        ref_num_patches = patch_shapes[0]

        # deeper layers (layer3) are bilinearly upsampled to the grid of the first layer (layer2)
        for i in range(1, len(features)):
            _features = features[i]
            patch_dims = patch_shapes[i]
            _features = _features.reshape(_features.shape[0], patch_dims[0], patch_dims[1], *_features.shape[2:])
            _features = _features.permute(0, -3, -2, -1, 1, 2)
            perm_base_shape = _features.shape
            _features = _features.reshape(-1, *_features.shape[-2:])
            _features = F.interpolate(
                _features.unsqueeze(1), size=(ref_num_patches[0], ref_num_patches[1]),
                mode="bilinear", align_corners=False,
            )
            _features = _features.squeeze(1)
            _features = _features.reshape(*perm_base_shape[:-2], ref_num_patches[0], ref_num_patches[1])
            _features = _features.permute(0, -2, -1, 1, 2, 3)
            _features = _features.reshape(len(_features), -1, *_features.shape[-3:])
            features[i] = _features
        features = [x.reshape(-1, *x.shape[-3:]) for x in features]

        features = self.forward_modules["preprocessing"](features)
        features = self.forward_modules["preadapt_aggregator"](features)
        return features.detach().cpu().numpy(), patch_shapes[0]

    # ------------------------------------------------------------------ training
    def fit(self, train_loader):
        _ = self.forward_modules.eval()
        {"U": self.fit_U, "F": self.fit_F, "W": self.fit_W}[self.mode](train_loader)

    def fit_U(self, train_loader):
        """PatchCore: 10 % coreset of the good-image patches, 1-NN scorer."""
        normal = []
        for batch in tqdm.tqdm(train_loader, desc="Computing support features...", leave=False):
            features, _ = self._embed(batch["image"].to(torch.float).to(self.device))
            normal.append(features)
        normal = np.concatenate(normal, axis=0)
        print(f"Collected {len(normal):,} normal patches (good images)")
        normal = self.featuresampler.run(normal)
        self.scorer = scorers.NearestNeighbourScorer(self.k_normal, common.FaissNN(True, 8))
        self.scorer.fit(normal)

    def fit_F(self, train_loader):
        """Normal bank: coreset of the good-image patches. Anomaly bank: coreset of the patches whose
        cell contains >= 1 mask pixel. The other patches of defect images are discarded.

        Note (kept as in the paper runs): the mask check is per batch of 2 images, so a good image that
        shares its batch with a defect image is discarded too (0-3 good images per fold).
        """
        normal, anomalous = [], []
        for batch in tqdm.tqdm(train_loader, desc="Computing support features...", leave=False):
            features, patch_shape = self._embed(batch["image"].to(torch.float).to(self.device))
            mask = batch["mask"].to(self.device)
            if mask.sum() > 0:
                batch_anomalous = self._anomalous_patches(features, mask, patch_shape)
                if len(batch_anomalous) > 0:
                    anomalous.append(batch_anomalous)
            else:
                normal.append(features)
        normal = np.concatenate(normal, axis=0)
        anomalous = np.concatenate(anomalous, axis=0)
        print(f"Collected {len(normal):,} normal and {len(anomalous):,} anomalous patches")

        # order of the two coreset calls fixes the RNG draws (normal first)
        normal = self.featuresampler.run(normal)
        anomalous = sampler.ApproximateGreedyCoresetSampler(self.anomaly_coreset, self.device).run(anomalous)
        print(f"Banks: normal {normal.shape}, anomaly {anomalous.shape}")
        self.scorer = scorers.DualBankScorer(self.k_normal, self.k_anomaly, self.device, gate=True)
        self.scorer.fit(normal, anomalous)

    def _anomalous_patches(self, features, masks, patch_shape):
        """Patches whose cell holds >= 1 defect pixel (max-pool of mask > 0.5 over the cell)."""
        if masks.ndim == 4 and masks.shape[1] == 1:
            masks = masks.squeeze(1)
        B, C = masks.shape[0], features.shape[1]
        H, W = patch_shape
        features = torch.from_numpy(features.reshape(B, H, W, C)).to(self.device).reshape(-1, C)
        kernel_size = (masks.shape[-2] // H, masks.shape[-1] // W)
        masks_binary = (masks > 0.5).float().unsqueeze(1)
        cell_has_defect = F.max_pool2d(masks_binary, kernel_size=kernel_size, stride=kernel_size, padding=0)
        return features[cell_has_defect.reshape(-1) > 0.5].cpu().numpy()

    def fit_W(self, train_loader):
        """Image labels only: normal coreset -> MIL adapter phi -> per defect image the outlier
        patches (1-NN distance in phi-space > mean + 2 std, at most 5 %) -> coreset = anomaly bank."""
        normal_images, defect_images = [], []
        for batch in tqdm.tqdm(train_loader, desc="Extracting features...", leave=False):
            features, _ = self._embed(batch["image"].to(torch.float).to(self.device))
            per_image = features.shape[0] // batch["image"].shape[0]
            for i, is_anomaly in enumerate(batch["is_anomaly"].tolist()):
                (defect_images if is_anomaly else normal_images).append(features[i * per_image : (i + 1) * per_image])

        normal = self.featuresampler.run(np.concatenate(normal_images, axis=0))
        print(f"Normal bank: {len(normal):,} patches; training the MIL adapter on "
              f"{len(defect_images)} defect / {len(normal_images)} good images")
        self.adapter_model = adapter.train_mil_adapter(normal, defect_images, normal_images, self.device, seed=self.seed)
        normal = adapter.apply_adapter(self.adapter_model, normal, self.device)
        defect_images = [adapter.apply_adapter(self.adapter_model, f, self.device) for f in defect_images]

        normal_nn = common.FaissNN(True, 8)
        normal_nn.fit(normal)
        candidates = np.concatenate([self._outlier_patches(f, normal_nn) for f in defect_images], axis=0)
        anomalous = sampler.ApproximateGreedyCoresetSampler(self.anomaly_coreset, self.device).run(candidates)
        print(f"Anomaly bank: {len(anomalous):,} of {len(candidates):,} candidate patches")
        self.scorer = scorers.DualBankScorer(self.k_normal, self.k_anomaly, self.device, gate=False)
        self.scorer.fit(normal, anomalous)

    @staticmethod
    def _outlier_patches(img_features, normal_nn, n_std=2.0, cap=0.05):
        distances = normal_nn.run(1, img_features)[0].flatten()
        candidates = np.where(distances > distances.mean() + n_std * distances.std())[0]
        max_keep = max(1, int(len(img_features) * cap))
        if len(candidates) == 0:
            keep = np.argsort(distances)[-1:]  # no outlier: the single farthest patch
        elif len(candidates) > max_keep:
            keep = candidates[np.argsort(distances[candidates])[-max_keep:]]
        else:
            keep = candidates
        return img_features[keep]

    # ------------------------------------------------------------------ inference
    def predict(self, test_loader):
        """-> image scores, anomaly maps, labels, GT masks (lists over the test set)"""
        _ = self.forward_modules.eval()
        scores, maps, labels_gt, masks_gt = [], [], [], []
        for batch in tqdm.tqdm(test_loader, desc="Inferring...", leave=False):
            labels_gt.extend(batch["is_anomaly"].numpy().tolist())
            masks_gt.extend(batch["mask"].numpy().tolist())
            _scores, _maps = self._predict(batch["image"])
            scores.extend(_scores)
            maps.extend(_maps)
        return scores, maps, labels_gt, masks_gt

    def _predict(self, images):
        images = images.to(torch.float).to(self.device)
        batchsize = images.shape[0]
        with torch.no_grad():
            features, patch_shape = self._embed(images)
            if self.adapter_model is not None:  # W: queries mapped into phi-space
                features = adapter.apply_adapter(self.adapter_model, features, self.device)
            patch_scores = self.scorer.predict(features)

            image_scores = self.patch_maker.unpatch_scores(patch_scores, batchsize=batchsize)
            image_scores = image_scores.reshape(*image_scores.shape[:2], -1)
            image_scores = self.patch_maker.score(image_scores)

            patch_scores = self.patch_maker.unpatch_scores(patch_scores, batchsize=batchsize)
            patch_scores = patch_scores.reshape(batchsize, patch_shape[0], patch_shape[1])
            maps = self.anomaly_segmentor.convert_to_segmentation(patch_scores)
        return list(image_scores), list(maps)
