# Based on PatchCore (github.com/amazon-science/patchcore-inspection, bin/run_patchcore.py),
# Copyright Amazon.com, Inc. or its affiliates, Apache-2.0.
# Modified for SuperPatchCore: argparse interface for one dataset / fold / seed and the three supervision modes.
"""Train and evaluate SuperPatchCore on one fold and one seed.

  python run.py --dataset softgel --mode fully --fold 0 --seed 1337 --data_root data
  python run.py --dataset ksdd2   --mode weakly --seed 42 --backbone radio

Modes: unsupervised (U, = PatchCore), fully (F, pixel masks), weakly (W, image labels only).

Prints and writes <out>/<dataset>_<mode>_<backbone>_fold<f>_seed<s>.json with
image_auroc, pixel_auroc, aupro (and image_ap, pixel_ap). scripts/run_all.sh loops folds x seeds.
"""
import argparse
import json
import logging
import os
import random

import numpy as np
import torch

from superpatchcore import backbones, configs, metrics
from superpatchcore.dataset import CSVDataset
from superpatchcore.model import SuperPatchCore

MODES = {"unsupervised": "U", "fully": "F", "weakly": "W"}


def fix_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(configs.DATASETS))
    p.add_argument("--mode", required=True, choices=list(MODES) + list(MODES.values()),
                   help="unsupervised | fully | weakly (short: U | F | W)")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--seed", type=int, default=1337)
    p.add_argument("--backbone", default="wideresnet50", choices=list(backbones.LAYERS))
    p.add_argument("--data_root", default="data")
    p.add_argument("--out", default="results")
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--save_maps", action="store_true", help="also save image scores and anomaly maps (.npz)")
    args = p.parse_args()
    mode = MODES.get(args.mode, args.mode)  # U | F | W
    mode_name = {v: k for k, v in MODES.items()}[mode]

    cfg = configs.DATASETS[args.dataset]
    if mode == "F" and not cfg["train_masks"]:
        raise SystemExit(f"{args.dataset} has no training masks: use unsupervised or weakly")
    split = configs.split_name(args.dataset, mode, args.fold)
    size = cfg["size"][args.backbone]
    batch = dict(batch_size=2, shuffle=False, num_workers=8, pin_memory=True)
    train_loader = torch.utils.data.DataLoader(
        CSVDataset(args.data_root, split, "train", size, include_defects=mode != "U"), **batch)
    test_loader = torch.utils.data.DataLoader(
        CSVDataset(args.data_root, split, "test", size, include_defects=True), **batch)

    device = torch.device(f"cuda:{args.gpu}")
    with torch.cuda.device(device.index):
        fix_seeds(args.seed)
        torch.cuda.empty_cache()
        model = SuperPatchCore(
            backbones.load(args.backbone), backbones.LAYERS[args.backbone], train_loader.dataset.imagesize, device,
            mode=mode,
            k_normal=configs.K_UNSUPERVISED if mode == "U" else cfg["k_normal"],
            k_anomaly=cfg["k_anomaly"], anomaly_coreset=cfg["coreset"], seed=args.seed,
        )
        model.fit(train_loader)
        scores, maps, labels, masks = model.predict(test_loader)

        # min-max normalisation (monotone: does not change any metric; kept from PatchCore)
        scores = np.array([scores])
        scores = (scores - scores.min(axis=-1).reshape(-1, 1)) / (
            scores.max(axis=-1).reshape(-1, 1) - scores.min(axis=-1).reshape(-1, 1))
        scores = np.mean(scores, axis=0)
        maps = np.array([maps])
        flat = maps.reshape(len(maps), -1)
        maps = (maps - flat.min(axis=-1).reshape(-1, 1, 1, 1)) / (
            flat.max(axis=-1).reshape(-1, 1, 1, 1) - flat.min(axis=-1).reshape(-1, 1, 1, 1))
        maps = np.mean(maps, axis=0)

        if cfg["eval_size"] and maps.shape[-1] != cfg["eval_size"]:  # same pixels for every backbone
            e = cfg["eval_size"]
            maps = torch.nn.functional.interpolate(
                torch.from_numpy(np.asarray(maps, dtype=np.float32)).unsqueeze(1), size=(e, e),
                mode="bilinear", align_corners=False).squeeze(1).numpy()
            m = torch.from_numpy(np.asarray(masks, dtype=np.float32))
            m = m.unsqueeze(1) if m.ndim == 3 else m
            masks = list(torch.nn.functional.interpolate(m, size=(e, e), mode="nearest-exact").numpy())

        results = metrics.compute_all(scores, labels, np.stack(maps), np.stack(masks), device)

    for k, v in results.items():
        print(f"{k}: {v:.6f}")
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.dataset}_{mode_name}_{args.backbone}_fold{args.fold}_seed{args.seed}"
    with open(os.path.join(args.out, tag + ".json"), "w") as fh:
        json.dump({"dataset": args.dataset, "mode": mode_name, "backbone": args.backbone, "split": split,
                   "fold": args.fold, "seed": args.seed, **results}, fh, indent=1)
    if args.save_maps:
        np.savez_compressed(os.path.join(args.out, tag + "_maps.npz"), scores=np.asarray(scores, dtype=np.float32),
                            maps=np.asarray(maps, dtype=np.float16), labels=np.asarray(labels),
                            masks=np.stack(masks).reshape(np.shape(maps)) > 0.5)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
