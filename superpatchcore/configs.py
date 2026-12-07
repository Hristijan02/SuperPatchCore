"""Per-dataset settings used for every number in the paper.

  splits      split CSVs (configs/splits/<name>.csv), one per fold
  splits_U    U uses other CSVs (Brain: all training defects are irrelevant for U, so brain_pf; F/W use
              brain_pfs = 500 representative training defect slices per fold, same test set)
  size        input H x W per backbone (WRN50: native size as in SuperSimpleNet; RADIO: square, multiple of 16)
  k_normal    k_N for F and W (U searches 3 neighbours and uses the nearest one)
  k_anomaly   k_A
  coreset     anomaly-bank coreset fraction (the normal bank is always a 10 % coreset)
  eval_size   pixel metrics at eval_size x eval_size for every backbone (None: at the input size)
  train_masks False: the training defects have image labels only, so F is not possible (U and W only)
"""
SEEDS = [1337, 42, 134841, 83783, 414]
K_UNSUPERVISED = 3


def _size(wrn, radio):
    return {"wideresnet50": wrn, "radio": radio}


DATASETS = {
    "softgel": dict(splits=["softgel_f0", "softgel_f1", "softgel_f2"], size=_size((144, 144), (576, 576)),
                    k_normal=3, k_anomaly=5, coreset=0.3, eval_size=None, train_masks=True),
    "capsule": dict(splits=["capsule_f0", "capsule_f1", "capsule_f2"], size=_size((320, 192), (576, 576)),
                    k_normal=5, k_anomaly=9, coreset=0.4, eval_size=None, train_masks=True),
    "ksdd2": dict(splits=["ksdd2"], size=_size((640, 232), (288, 288)),
                  k_normal=3, k_anomaly=9, coreset=0.2, eval_size=None, train_masks=True),
    "brain": dict(splits=["brain_pfs_f0", "brain_pfs_f1", "brain_pfs_f2"],
                  splits_U=["brain_pf_f0", "brain_pf_f1", "brain_pf_f2"], size=_size((240, 240), (480, 480)),
                  k_normal=3, k_anomaly=5, coreset=0.3, eval_size=240, train_masks=True),
    "liver": dict(splits=["liver_pf_f0", "liver_pf_f1", "liver_pf_f2"], size=_size((240, 240), (480, 480)),
                  k_normal=3, k_anomaly=5, coreset=0.3, eval_size=240, train_masks=True),
    "vad": dict(splits=["vad"], size=_size((256, 256), (512, 512)),
                k_normal=3, k_anomaly=5, coreset=0.3, eval_size=256, train_masks=False),
    "ispad": dict(splits=["ispad_lsm1"], size=_size((256, 256), (512, 512)),
                  k_normal=3, k_anomaly=5, coreset=0.3, eval_size=256, train_masks=False),
}


def split_name(dataset, mode, fold):
    cfg = DATASETS[dataset]
    splits = cfg.get("splits_U", cfg["splits"]) if mode == "U" else cfg["splits"]
    return splits[fold]
