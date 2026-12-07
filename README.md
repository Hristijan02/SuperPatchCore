# SuperPatchCore

PatchCore with a second, **anomaly** memory bank, for three levels of supervision:

| Mode (`--mode`) | Training data | What is added to PatchCore |
|---|---|---|
| **Unsupervised** (`unsupervised`, U) | normal images | nothing: this is PatchCore |
| **Fully supervised** (`fully`, F) | normal images + defect images with **pixel masks** | anomaly bank of the masked patches, distance ratio, single-layer gate |
| **Weakly supervised** (`weakly`, W) | normal images + defect images with **image labels only** | MIL feature adapter, anomaly bank of outlier patches, distance ratio |

The backbone stays frozen in every mode. Fully supervised trains only a single-layer neural network gate (1,025 parameters). Weakly supervised trains only a small residual adapter (about 1 M parameters) for 400 steps.

## Method

All three modes share the PatchCore features ([model.py `_embed`](superpatchcore/model.py#L70-L102)):
- frozen WideResNet-50-2, layers `layer2` + `layer3`;
- 3×3 neighbourhood aggregation;
- each layer pooled to 1024-d, then the layers merged to one 1024-d vector per patch;
- `layer3` bilinearly upsampled to the `layer2` grid.

The **normal bank** is a 10 % approximate greedy coreset of all good-image patches ([sampler.py](superpatchcore/sampler.py)). Distances are exact squared L2 distances from faiss ([common.py `FaissNN`](superpatchcore/common.py#L15-L36)).

Every mode scores images and maps the same way ([model.py `_predict`](superpatchcore/model.py#L212-L228)):
- **image score** = max over the patch scores;
- **anomaly map** = the same patch scores, bilinearly upsampled and Gaussian-smoothed (σ = 4).

### Unsupervised (U) = PatchCore ([`fit_U`](superpatchcore/model.py#L109-L119))
s(x) = squared L2 distance to the nearest patch in the normal bank ([scorers.py `NearestNeighbourScorer`](superpatchcore/scorers.py#L19-L32)).

### Fully supervised (F): pixel masks ([`fit_F`](superpatchcore/model.py#L121-L147))
1. **Anomaly bank.** A patch is anomalous if its cell contains at least 1 mask pixel ([`_anomalous_patches`](superpatchcore/model.py#L149-L159)). The anomaly bank is a greedy coreset of those patches, with the coreset fraction set per dataset. The other patches of defect images are discarded.
2. **Gate.** g is a single-layer neural network (one linear layer, sigmoid output) on the 1024-d patch feature ([scorers.py `SingleLayerGate`](superpatchcore/scorers.py#L35-L77)):
   - trained on the bank patches themselves (normal bank = 0, anomaly bank = 1);
   - class-balanced binary cross-entropy with an L2 penalty, full-batch L-BFGS.
3. **Score** ([scorers.py `DualBankScorer.predict`](superpatchcore/scorers.py#L106-L114)):

       s(x) = d_N(x) / (d_A(x) + 1e-10) · sigmoid(g(x))

   d_N and d_A are the means of the k_N and k_A nearest squared distances to the normal bank and the anomaly bank.

### Weakly supervised (W): image labels only ([`fit_W`](superpatchcore/model.py#L161-L184))
1. **Normal bank** as in the unsupervised mode.
2. **MIL adapter** φ(x) = x + W₂ ReLU(W₁x) ([adapter.py](superpatchcore/adapter.py)):
   - hidden size 512; W₂ starts at zero, so φ starts as the identity;
   - image score = mean of the top-5 patch distances to the normal bank;
   - loss = BCE against the **image label**, plus an identity anchor on good-image patches;
   - 400 Adam steps (lr 1e-4), 8 defect + 8 good images per step.
3. **Pseudo-anomalous patches.** Map the normal bank and the defect images into φ-space. In every defect image, keep the patches whose 1-NN distance to the normal bank exceeds mean + 2·std of that image, at most 5 % of its patches ([`_outlier_patches`](superpatchcore/model.py#L187-L197)).
4. **Anomaly bank** = greedy coreset of these candidate patches.
5. **Score:** s(x) = d_N(φ(x)) / (d_A(φ(x)) + 1e-10). There is no gate.

The weakly supervised mode never reads a mask, only the label `good` or `defect` from the split file.

## Installation

```bash
conda create -n superpatchcore python=3.10 -y && conda activate superpatchcore
pip install -r requirements.txt        # torch 2.1.2 / CUDA 11.8, faiss-gpu 1.7.2, anomalib 0.7.0
```
You need a CUDA GPU, because the faiss search runs on the GPU. WideResNet-50 runs fit in 12 GB.

## Data

Put the datasets under one root (default `data/`), in their official layout:

```
data/
  SensumSODF/{capsule,softgel}/{negative,positive}/...   + sensum_splits/ (SuperSimpleNet's 3-fold split files)
  KolektorSDD2/{train,test}/<id>.png, <id>_GT.png
  Brain_AD/{train/good, valid, test}/...                 BMAD Brain MRI
  Liver_AD/{train/good, valid, test}/...                 BMAD Liver CT
  VAD/{train,test,ground_truth}/...
  ISP-AD/{unsupervised/LSM_1, supervised_LSM_1}/...
```

| Dataset | Source | Folds | Protocol |
|---|---|---|---|
| SensumSODF (Softgel, Capsule) | [sensum.eu](https://www.sensum.eu/sensumsodf-dataset/); split files from [SuperSimpleNet](https://github.com/blaz-r/SuperSimpleNet) | 3 | SuperSimpleNet's folds; all training defects have masks |
| KolektorSDD2 | [vicos.si](https://www.vicos.si/resources/kolektorsdd2/) | 1 | official train / test |
| Brain MRI, Liver CT | [BMAD](https://github.com/DorisBao/BMAD) | 3 | patient-disjoint folds (below) |
| VAD | [SegAD, CVPR 2024](https://github.com/abc-125/segad) | 1 | official; training defects have image labels only (unsupervised and weakly supervised only) |
| ISP-AD LSM-1 | [Zenodo 14911043](https://zenodo.org/records/14911043) | 1 | official; training defects have image labels only (unsupervised and weakly supervised only), centre-cropped 512 → 256 |

The split files ship with the repo in [configs/splits/](configs/splits/): one CSV per fold, with columns `split,label,image,mask,crop` ([dataset.py](superpatchcore/dataset.py)).

Before the first run, create the derived files (binarised masks, ISP-AD crops) and check that every listed file exists:

```bash
python scripts/prepare_data.py data
```

[scripts/make_splits.py](scripts/make_splits.py) rebuilds all 18 split files from the official datasets. Its output is byte-identical to the shipped CSVs.

**Brain and Liver splits.** BMAD's training set has only normal slices. So the BMAD valid and test slices are pooled and split into 3 folds **by patient**: no patient appears in both train and test ([`patient_folds`](scripts/make_splits.py#L125-L186)).
- Fold f: test = all slices of the fold-f patients.
- Training: the other patients' slices plus the BMAD training normals (Brain: a fixed random 2000).
- Brain fully and weakly supervised use 500 training defect slices per fold (`brain_pfs`), chosen stratified by defect area and patient-first. Unsupervised uses `brain_pf`, which has the same test set.

## Running

```bash
# one run: dataset, mode (unsupervised | fully | weakly), fold, seed
python run.py --dataset softgel --mode fully --fold 0 --seed 1337 --data_root data

# all folds x the 5 paper seeds (1337 42 134841 83783 414), then mean ± std
GPU=0 DATA_ROOT=data scripts/run_all.sh softgel fully
GPU=0 DATA_ROOT=data scripts/run_all.sh ksdd2 weakly radio

# Sensum = Softgel + Capsule, averaged per seed
python scripts/aggregate.py results/softgel_fully_wideresnet50 results/capsule_fully_wideresnet50
```

Each run writes `<out>/<dataset>_<mode>_<backbone>_fold<f>_seed<s>.json` with `image_auroc`, `pixel_auroc` and `aupro` (plus `image_ap` and `pixel_ap`). `--save_maps` also saves the image scores and anomaly maps.

**Mean ± std** follows SuperSimpleNet ([aggregate.py](scripts/aggregate.py)): for each seed, average over the folds (and categories), then take the mean and the sample std (ddof = 1) over the 5 seeds.

## Settings

All values are fixed per dataset in [configs.py](superpatchcore/configs.py#L22-L38) and used for every result.

| Dataset | WRN50 input H×W | RADIO input | k_N / k_A (fully, weakly) | Anomaly coreset | Pixel metrics at |
|---|---|---|---|---|---|
| Softgel | 144×144 | 576×576 | 3 / 5 | 0.3 | input size |
| Capsule | 320×192 | 576×576 | 5 / 9 | 0.4 | input size |
| KSDD2 | 640×232 | 288×288 | 3 / 9 | 0.2 | input size |
| Brain | 240×240 | 480×480 | 3 / 5 | 0.3 | 240×240 |
| Liver | 240×240 | 480×480 | 3 / 5 | 0.3 | 240×240 |
| VAD | 256×256 | 512×512 | 3 / 5 | 0.3 | 256×256 |
| ISP-AD | 256×256 | 512×512 | 3 / 5 | 0.3 | 256×256 |

Shared by all datasets:
- normal coreset 10 %;
- unsupervised uses the nearest neighbour only;
- batch size 2;
- weakly supervised: MIL adapter as described above, outlier threshold mean + 2·std, cap 5 %.

**Evaluation** ([metrics.py](superpatchcore/metrics.py)):
- image AUROC;
- pixel AUROC over all test pixels;
- AUPRO up to FPR 0.3, using the anomalib 0.7 implementation that SuperSimpleNet also uses.

Test masks are resized with nearest-neighbour interpolation. Where a pixel-metric size is set, the maps are resized bilinearly and the masks nearest-exact, so every backbone is scored on the same pixels ([run.py](run.py#L83-L90)).

**Optional backbone** (`--backbone radio`): RADIOv2.5-L loads through `torch.hub` from [NVlabs/RADIO](https://github.com/NVlabs/RADIO), pinned to the commit used for the paper. To use a local clone, set `RADIO_REPO=<path>`. RADIO has its own license and is not part of this repository.

## Results

Mean ± std over 5 seeds: image AUROC / pixel AUROC / AUPRO, in %. Sensum = mean of Softgel and Capsule.

**WideResNet-50**

| | Unsupervised (PatchCore) | Fully supervised (masks) | Weakly supervised (image labels) |
|---|---|---|---|
| Sensum | 93.5±0.2 / 99.3±0.0 / 95.2±0.1 | 96.9±0.1 / 99.3±0.0 / 96.8±0.1 | 97.1±0.1 / 99.1±0.0 / 96.7±0.1 |
| KSDD2 | 96.6±0.1 / 98.8±0.0 / 98.1±0.0 | 99.0±0.1 / 99.6±0.0 / 98.9±0.1 | 99.3±0.2 / 96.6±0.2 / 96.8±0.2 |
| Brain | 90.8±0.2 / 98.2±0.0 / 86.7±0.0 | 97.6±0.0 / 98.9±0.0 / 89.5±0.1 | 97.6±0.1 / 98.5±0.0 / 88.6±0.2 |
| Liver | 75.0±0.1 / 98.9±0.0 / 94.9±0.0 | 90.2±0.7 / 99.0±0.1 / 93.6±0.8 | 85.3±0.3 / 98.9±0.0 / 95.1±0.1 |
| VAD | 93.5±0.2 / 97.7±0.0 / 89.7±0.1 | – | 94.4±0.3 / 94.6±0.2 / 88.2±0.3 |
| ISP-AD | 91.3±0.4 / 96.7±0.1 / 81.0±0.2 | – | 98.7±0.2 / 98.7±0.1 / 93.1±0.4 |

**RADIOv2.5-L**

| | Unsupervised (PatchCore) | Fully supervised (masks) | Weakly supervised (image labels) |
|---|---|---|---|
| Sensum | 91.6±0.1 / 99.4±0.0 / 94.4±0.1 | 98.0±0.1 / 99.5±0.0 / 97.6±0.0 | 91.6±0.3 / 99.2±0.0 / 95.0±0.2 |
| KSDD2 | 96.9±0.1 / 98.9±0.0 / 91.2±0.3 | 99.1±0.1 / 99.4±0.0 / 96.3±0.2 | 98.9±0.2 / 99.1±0.1 / 94.4±0.4 |
| Brain | 93.3±0.1 / 98.2±0.0 / 82.1±0.0 | 97.9±0.0 / 98.7±0.0 / 85.0±0.1 | 97.4±0.0 / 98.9±0.0 / 87.9±0.0 |
| Liver | 76.3±0.1 / 98.2±0.0 / 90.2±0.2 | 89.8±0.2 / 98.8±0.0 / 93.3±0.1 | 77.9±0.1 / 97.7±0.0 / 89.3±0.1 |
| VAD | 90.7±0.1 / 96.5±0.1 / 87.8±0.2 | – | 94.4±0.2 / 95.1±0.3 / 89.3±0.2 |
| ISP-AD | 98.5±0.2 / 91.7±0.2 / 66.2±0.3 | – | 100.0±0.0 / 98.0±0.1 / 90.4±0.3 |

VAD and ISP-AD have no training masks, so the fully supervised mode is not run on them.

## Repository

| Path | Content |
|---|---|
| [run.py](run.py) | one training and evaluation run (dataset, mode, fold, seed, backbone) |
| [superpatchcore/model.py](superpatchcore/model.py) | features, `fit_U` / `fit_F` / `fit_W` (unsupervised / fully / weakly), inference |
| [superpatchcore/scorers.py](superpatchcore/scorers.py) | 1-NN scorer (unsupervised), two-bank ratio scorer (fully, weakly), single-layer gate (fully) |
| [superpatchcore/adapter.py](superpatchcore/adapter.py) | MIL adapter (weakly) |
| [superpatchcore/sampler.py](superpatchcore/sampler.py) | approximate greedy coreset |
| [superpatchcore/common.py](superpatchcore/common.py) | backbone hooks, patch aggregation, faiss kNN, map upsampling |
| [superpatchcore/backbones.py](superpatchcore/backbones.py) | WideResNet-50, RADIOv2.5-L |
| [superpatchcore/dataset.py](superpatchcore/dataset.py) | split-CSV loader |
| [superpatchcore/metrics.py](superpatchcore/metrics.py) | image AUROC, pixel AUROC, AUPRO |
| [superpatchcore/configs.py](superpatchcore/configs.py) | per-dataset settings |
| [configs/splits/](configs/splits/) | all train / test splits |
| [scripts/](scripts/) | `prepare_data.py`, `make_splits.py`, `run_all.sh`, `aggregate.py` |

## License and acknowledgements

SuperPatchCore is built on the official PatchCore code ([amazon-science/patchcore-inspection](https://github.com/amazon-science/patchcore-inspection), Copyright Amazon.com, Inc. or its affiliates). It is released under the same **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)). Files taken from PatchCore and modified say so in their header.

The datasets are not included and keep their own licenses; several are non-commercial (e.g. SensumSODF, KolektorSDD2, ISP-AD: CC BY-NC-SA 4.0). The Sensum folds are SuperSimpleNet's split files.

If you use this code, please cite our paper (reference added on publication) and PatchCore. All three modes, fully and weakly supervised included, are built on the PatchCore code and features, so the PatchCore citation applies to every mode:

```bibtex
@inproceedings{roth2022towards,
  title     = {Towards Total Recall in Industrial Anomaly Detection},
  author    = {Roth, Karsten and Pemula, Latha and Zepeda, Joaquin and Sch{\"o}lkopf, Bernhard and Brox, Thomas and Gehler, Peter},
  booktitle = {CVPR},
  year      = {2022}
}
```
