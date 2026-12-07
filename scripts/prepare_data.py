"""Create the derived files the split CSVs point to, then check that every listed file exists.

  <dataset>/derived/masks/...         binarised copies of the masks (VAD > 127, Brain / Liver > 0)
  ISP-AD/derived/train_defects_c256/  ISP-AD training defects, centre 256 x 256 crop of the 512 px images

Usage: python scripts/prepare_data.py <data_root>
"""
import csv
import glob
import os
import sys

from PIL import Image

SPLITS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "splits")
THRESHOLD = {"VAD": 127, "Brain_AD": 0, "Liver_AD": 0}


def derive(root, rel):
    dst = os.path.join(root, rel)
    if os.path.exists(dst):
        return
    parts = rel.split("/")
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if parts[1:3] == ["derived", "masks"]:
        src = os.path.join(root, parts[0], *parts[3:])
        thr = THRESHOLD[parts[0]]
        Image.open(src).convert("L").point(lambda v: 255 if v > thr else 0).save(dst)
    elif rel.startswith("ISP-AD/derived/train_defects_c256/"):
        im = Image.open(os.path.join(root, "ISP-AD/supervised_LSM_1/train/defects", parts[-1]))
        w, h = im.size
        im.crop(((w - 256) // 2, (h - 256) // 2, (w + 256) // 2, (h + 256) // 2)).save(dst)


def main():
    root = os.path.abspath(sys.argv[1])
    for path in sorted(glob.glob(os.path.join(SPLITS, "*.csv"))):
        rows = list(csv.DictReader(open(path)))
        datasets = {r["image"].split("/")[0] for r in rows}
        if not all(os.path.isdir(os.path.join(root, d)) for d in datasets):
            print(f"skip {os.path.basename(path)}: {', '.join(sorted(datasets))} not under {root}")
            continue
        missing = 0
        for r in rows:
            for rel in (r["image"], r["mask"]):
                if rel and "/derived/" in rel:
                    derive(root, rel)
                if rel and not os.path.exists(os.path.join(root, rel)):
                    missing += 1
        print(f"{os.path.basename(path)}: {len(rows)} rows, {missing} missing files")


if __name__ == "__main__":
    main()
