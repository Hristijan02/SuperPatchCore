"""Mean +/- std over seeds, as reported in the paper (and in SuperSimpleNet):
for every seed, average the folds (and, with several directories, the categories, e.g. Sensum = Softgel + Capsule),
then mean and sample std (ddof = 1) over the seeds.

Usage: python scripts/aggregate.py results/softgel_F_wideresnet50 [results/capsule_F_wideresnet50 ...]
"""
import glob
import json
import os
import sys

import numpy as np

METRICS = ["image_auroc", "pixel_auroc", "aupro"]


def per_seed(run_dir):
    """{seed: {metric: mean over folds}}"""
    runs = [json.load(open(f)) for f in glob.glob(os.path.join(run_dir, "*.json"))]
    seeds = sorted({r["seed"] for r in runs})
    return {s: {m: float(np.mean([r[m] for r in runs if r["seed"] == s])) for m in METRICS} for s in seeds}


def main():
    dirs = [d for d in sys.argv[1:] if os.path.isdir(d)]
    if not dirs:
        sys.exit(__doc__)
    tables = [per_seed(d) for d in dirs]
    seeds = sorted(set.intersection(*[set(t) for t in tables]))
    print(" + ".join(os.path.basename(d.rstrip("/")) for d in dirs), f"({len(seeds)} seeds)")
    for m in METRICS:
        v = np.array([np.mean([t[s][m] for t in tables]) for s in seeds]) * 100
        sd = v.std(ddof=1) if len(v) > 1 else float("nan")
        print(f"  {m:12s} {v.mean():6.2f} +/- {sd:.2f}")


if __name__ == "__main__":
    main()
