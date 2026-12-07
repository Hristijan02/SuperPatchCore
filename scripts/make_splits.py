"""Rebuild configs/splits/*.csv from the official datasets (the shipped CSVs are the output of this script).

Also writes the derived files the CSVs point to (binarised masks, ISP-AD centre crops), so after
`python scripts/make_splits.py <data_root> --out /tmp/splits` the split CSVs can be diffed with the shipped ones.
For training only `scripts/prepare_data.py` is needed (derived files, no CSV changes).

  softgel_f*, capsule_f*  SensumSODF, SuperSimpleNet's 3-fold split files (sensum_splits/, train defects
                          all segmented: pos_100.pckl)
  ksdd2                   KolektorSDD2 official train / test; defect = non-empty *_GT.png
  vad                     VAD official train / test (train defects: image labels only)
  ispad_lsm1              ISP-AD LSM-1 official train / test; train defects (image labels only) centre-cropped
                          from 512 to 256 px (same scale as the test images)
  brain_pf_f*, liver_pf_f*  patient-disjoint 3 folds over the pooled BMAD valid + test slices (README, Data)
  brain_pfs_f*            brain_pf with 500 representative training defect slices per fold

Usage: python scripts/make_splits.py <data_root> [--out configs/splits]
"""
import csv
import hashlib
import itertools
import os
import pickle
import random
import sys

import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "configs", "splits")


def ls(root, rel):
    return sorted(f for f in os.listdir(os.path.join(root, rel)) if f.lower().endswith((".png", ".jpg", ".bmp")))


def row(split, label, image, mask="", crop=0):
    return {"split": split, "label": label, "image": image, "mask": mask, "crop": crop}


def write(name, rows, root):
    for r in rows:
        for k in ("image", "mask"):
            assert not r[k] or os.path.exists(os.path.join(root, r[k])), r[k]
    with open(os.path.join(OUT, f"{name}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["split", "label", "image", "mask", "crop"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    c = {}
    for r in rows:
        key = (r["split"], r["label"], "mask" if r["mask"] else "nomask")
        c[key] = c.get(key, 0) + 1
    print(name, dict(sorted(c.items())))


def binarize(root, rel, thr):
    """0/255 copy of a mask under <dataset>/derived/masks/ (VAD: anti-aliased -> > 127; BMAD: > 0)."""
    parts = rel.split("/")
    dst_rel = "/".join([parts[0], "derived", "masks"] + parts[1:])
    dst = os.path.join(root, dst_rel)
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        Image.open(os.path.join(root, rel)).convert("L").point(lambda v: 255 if v > thr else 0).save(dst)
    return dst_rel


def sensum(root):
    for cls in ("softgel", "capsule"):
        for fold in range(3):
            rows = []
            for split in ("train", "test"):
                d = os.path.join(root, "SensumSODF", "sensum_splits", cls, str(fold), split)
                for sid, _ in pickle.load(open(os.path.join(d, "neg.pckl"), "rb")):
                    rows.append(row(split, "good", f"SensumSODF/{cls}/negative/data/{sid:03d}.png"))
                pos = "pos_100.pckl" if split == "train" else "pos.pckl"
                for sid, segmented in pickle.load(open(os.path.join(d, pos), "rb")):
                    mask = f"SensumSODF/{cls}/positive/annotation/{sid:03d}.png" if segmented else ""
                    rows.append(row(split, "defect", f"SensumSODF/{cls}/positive/data/{sid:03d}.png", mask))
            write(f"{cls}_f{fold}", rows, root)


def ksdd2(root):
    rows = []
    for split in ("train", "test"):
        good, defect = [], []
        for f in ls(root, f"KolektorSDD2/{split}"):
            if f.endswith("_GT.png"):
                continue
            gt = f"KolektorSDD2/{split}/{f[:-4]}_GT.png"
            if os.path.exists(os.path.join(root, gt)) and np.asarray(Image.open(os.path.join(root, gt))).any():
                defect.append(row(split, "defect", f"KolektorSDD2/{split}/{f}", gt))
            else:
                good.append(row(split, "good", f"KolektorSDD2/{split}/{f}"))
        rows += defect + good
    write("ksdd2", rows, root)


def vad(root):
    rows = [row("train", "good", f"VAD/train/good/{f}") for f in ls(root, "VAD/train/good")]
    rows += [row("train", "defect", f"VAD/train/bad/{f}") for f in ls(root, "VAD/train/bad")]
    rows += [row("test", "good", f"VAD/test/good/{f}") for f in ls(root, "VAD/test/good")]
    for img_dir, gt_dir in (("bad", "bad"), ("bad_unseen_defects", "bad_unseen")):
        rows += [row("test", "defect", f"VAD/test/{img_dir}/{f}", binarize(root, f"VAD/ground_truth/{gt_dir}/{f}", 127))
                 for f in ls(root, f"VAD/test/{img_dir}")]
    write("vad", rows, root)


def ispad_lsm1(root):
    u = "ISP-AD/unsupervised/LSM_1"
    rows = [row("train", "good", f"{u}/train/good/{f}") for f in ls(root, f"{u}/train/good")]
    s, dv = "ISP-AD/supervised_LSM_1/train/defects", "ISP-AD/derived/train_defects_c256"
    os.makedirs(os.path.join(root, dv), exist_ok=True)
    for f in ls(root, s):
        dst = os.path.join(root, dv, f)
        if not os.path.exists(dst):
            im = Image.open(os.path.join(root, s, f))
            w, h = im.size
            im.crop(((w - 256) // 2, (h - 256) // 2, (w + 256) // 2, (h + 256) // 2)).save(dst)
    rows += [row("train", "defect", f"{dv}/{f}") for f in ls(root, dv)]
    rows += [row("test", "good", f"{u}/test/good/{f}") for f in ls(root, f"{u}/test/good")]
    for g in ("area", "points"):
        rows += [row("test", "defect", f"{u}/test/{g}/{f}", f"{u}/ground_truth/{g}/{f}") for f in ls(root, f"{u}/test/{g}")]
    write("ispad_lsm1", rows, root)


def patient_folds(root, organ, k=3, normal_cap=None, seed=0):
    """Pool the BMAD valid + test slices of <organ>_AD (duplicates by pixel md5 kept once, the test copy wins),
    group them by patient (<patient>_<slice>.png) and assign patients to k folds so that every fold gets
    ~1/k of the normal AND of the defect slices (exhaustive search for <= 12 patients, else greedy).
    Fold f: test = all slices of the fold-f patients; train = BMAD train/good normals (Brain: fixed random
    2000, seed 0) + the normal and defect (with mask) slices of the other folds' patients."""
    o = f"{organ}_AD"
    pool, seen = [], set()
    for sp in ("test", "valid"):
        for lab, sub in (("good", "good"), ("defect", "Ungood")):
            for f in ls(root, f"{o}/{sp}/{sub}/img"):
                rel = f"{o}/{sp}/{sub}/img/{f}"
                h = hashlib.md5(np.array(Image.open(os.path.join(root, rel)).convert("L")).tobytes()).hexdigest()
                if h in seen:
                    continue
                seen.add(h)
                mask = binarize(root, f"{o}/{sp}/{sub}/anomaly_mask/{f}", 0) if lab == "defect" else ""
                pool.append((f.split("_")[0], lab, rel, mask))
    pat = {}
    for pid, lab, rel, mask in pool:
        pat.setdefault(pid, [0, 0])[lab == "defect"] += 1
    tot = [sum(v[0] for v in pat.values()), sum(v[1] for v in pat.values())]

    def cost(loads):
        return sum(((l[c] / tot[c]) - 1 / k) ** 2 for l in loads for c in (0, 1))

    pids = sorted(pat)
    if len(pids) <= 12:  # Liver: exhaustive, >= 3 patients per fold
        best = None
        for a in itertools.product(range(k), repeat=len(pids)):
            if min(a.count(f) for f in range(k)) < 3:
                continue
            loads = [[0, 0] for _ in range(k)]
            for p_, f in zip(pids, a):
                loads[f][0] += pat[p_][0]
                loads[f][1] += pat[p_][1]
            c = cost(loads)
            if best is None or c < best[0]:
                best = (c, a)
        fold_of = dict(zip(pids, best[1]))
    else:  # Brain: greedy, largest patients first
        rng = random.Random(seed)
        order = sorted(pids, key=lambda p_: (-(pat[p_][0] + pat[p_][1]), rng.random()))
        loads, fold_of = [[0, 0] for _ in range(k)], {}
        for p_ in order:
            def after(f):
                trial = [l[:] for l in loads]
                trial[f][0] += pat[p_][0]
                trial[f][1] += pat[p_][1]
                return cost(trial)
            f = min(range(k), key=after)
            fold_of[p_] = f
            loads[f][0] += pat[p_][0]
            loads[f][1] += pat[p_][1]
    normals = [f"{o}/train/good/{f}" for f in ls(root, f"{o}/train/good")]
    if normal_cap and len(normals) > normal_cap:
        normals = sorted(random.Random(seed).sample(normals, normal_cap))
    for f in range(k):
        rows = [row("train", "good", n) for n in normals]
        rows += [row("test" if fold_of[pid] == f else "train", lab, rel, mask) for pid, lab, rel, mask in pool]
        assert not {p for p, *_ in pool if fold_of[p] != f} & {p for p, *_ in pool if fold_of[p] == f}
        write(f"{organ.lower()}_pf_f{f}", rows, root)


def subsample_defects(root, base, n, out, seed=0):
    """Keep n training defect slices per fold: strata = deciles of the defect area, each decile gets n x its
    share (largest remainder), patient-first inside a decile. Test set and training normals unchanged."""
    f = 0
    while os.path.exists(os.path.join(OUT, f"{base}_f{f}.csv")):
        rows = list(csv.DictReader(open(os.path.join(OUT, f"{base}_f{f}.csv"))))
        tr = [r for r in rows if r["split"] == "train" and r["label"] == "defect"]
        for r in tr:
            r["_pid"] = os.path.splitext(os.path.basename(r["image"]))[0].split("_")[0]
            r["_area"] = float((np.asarray(Image.open(os.path.join(root, r["mask"])).convert("L")) > 0).mean())
        rng = random.Random(seed + f)
        areas = np.array([r["_area"] for r in tr])
        dec = np.searchsorted(np.quantile(areas, np.linspace(0, 1, 11)[1:-1]), areas, "right")
        m = min(n, len(tr))
        share = np.array([np.sum(dec == d) for d in range(10)]) * m / len(tr)
        alloc = np.floor(share).astype(int)
        for d in np.argsort(-(share - alloc))[: m - alloc.sum()]:
            alloc[d] += 1
        chosen = []
        for d in range(10):
            cand = list(np.where(dec == d)[0])
            rng.shuffle(cand)
            used = {}
            while len([c for c in chosen if dec[c] == d]) < alloc[d]:
                i = min(cand, key=lambda j: used.get(tr[j]["_pid"], 0))
                cand.remove(i)
                used[tr[i]["_pid"]] = used.get(tr[i]["_pid"], 0) + 1
                chosen.append(i)
        keep = {id(tr[i]) for i in chosen}
        write(f"{out}_f{f}", [r for r in rows if not (r["split"] == "train" and r["label"] == "defect") or id(r) in keep], root)
        f += 1


if __name__ == "__main__":
    data_root = os.path.abspath(sys.argv[1])
    if "--out" in sys.argv:
        OUT = sys.argv[sys.argv.index("--out") + 1]
        os.makedirs(OUT, exist_ok=True)
    sensum(data_root)
    ksdd2(data_root)
    vad(data_root)
    ispad_lsm1(data_root)
    patient_folds(data_root, "Brain", normal_cap=2000)
    patient_folds(data_root, "Liver")
    subsample_defects(data_root, "brain_pf", 500, "brain_pfs")
