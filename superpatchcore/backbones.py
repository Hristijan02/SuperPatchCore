# The WideResNet-50 entry is taken from PatchCore (github.com/amazon-science/patchcore-inspection,
# src/patchcore/backbones.py), Copyright Amazon.com, Inc. or its affiliates, Apache-2.0; modified for
# SuperPatchCore (the RADIO backbone was added).
"""Frozen backbones and the layers the patch features come from.

  wideresnet50  torchvision WideResNet-50-2, ImageNet weights; layers layer2 + layer3 (strides 8, 16)
  radio         RADIOv2.5-L (NVlabs/RADIO via torch.hub); last-layer spatial tokens (stride 16)
"""
import os

import torch
import torchvision

LAYERS = {"wideresnet50": ["layer2", "layer3"], "radio": ["spatial"]}
RADIO_COMMIT = "4ffaf15d0ff48197c194e306772bdb5fb92db230"  # NVlabs/RADIO commit used for the paper


def load(name):
    if name == "wideresnet50":
        return torchvision.models.wide_resnet50_2(pretrained=True)
    if name == "radio":
        return RadioBackbone()
    raise ValueError(f"unknown backbone {name}; choose from {list(LAYERS)}")


class _ImageNetToUnit(torch.nn.Module):
    """The loaders normalise with ImageNet statistics; RADIO expects [0, 1] and normalises itself."""

    def __init__(self):
        super().__init__()
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def unit(self, x):
        return x * self.std + self.mean


class RadioBackbone(_ImageNetToUnit):
    """RADIOv2.5-L last-layer spatial tokens as one NCHW layer named "spatial" (input: multiple of 16)."""

    def __init__(self, version="radio_v2.5-l"):
        super().__init__()
        repo = os.environ.get("RADIO_REPO")  # a local clone of NVlabs/RADIO, or torch.hub from GitHub
        if repo:
            self.radio = torch.hub.load(repo, "radio_model", source="local", version=version, progress=False)
        else:
            self.radio = torch.hub.load(f"NVlabs/RADIO:{RADIO_COMMIT}", "radio_model", version=version,
                                        progress=False, skip_validation=True, trust_repo=True)
        self.radio = self.radio.float()
        self.spatial = torch.nn.Identity()

    def forward(self, x):
        _, feats = self.radio(self.unit(x), feature_fmt="NCHW")
        return self.spatial(feats)
