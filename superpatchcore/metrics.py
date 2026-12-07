"""The paper metrics: image AUROC, pixel AUROC and AUPRO (FPR <= 0.3, anomalib 0.7 implementation,
as in the SuperSimpleNet evaluation). Image AP and pixel AP are printed as well."""
import numpy as np
import sklearn.metrics
import torch
from anomalib.utils.metrics import AUPRO


def aupro(maps, masks, fpr_limit=0.3, device="cpu"):
    """maps [N, H, W] scores, masks [N, H, W] binary."""
    am = torch.from_numpy(maps).float()
    gt = (torch.from_numpy(masks).float() > 0.5).float()
    try:  # on cuda, anomalib labels the connected components on the GPU
        metric = AUPRO(fpr_limit=fpr_limit).to(device)
        metric.update(am.to(device), gt.to(device))
        return metric.compute().item()
    except torch.cuda.OutOfMemoryError:  # large test sets: the same metric on CPU
        torch.cuda.empty_cache()
        metric = AUPRO(fpr_limit=fpr_limit)
        metric.update(am, gt)
        return metric.compute().item()


def compute_all(scores, labels, maps, masks, device):
    """scores [N], labels [N] (1 = defect), maps [N, H, W], masks [N, H, W]"""
    maps = np.asarray(maps, dtype=np.float32)
    gt = np.asarray(masks).reshape(maps.shape) > 0.5
    return {
        "image_auroc": sklearn.metrics.roc_auc_score(labels, scores),
        "pixel_auroc": sklearn.metrics.roc_auc_score(gt.ravel(), maps.ravel()),
        "aupro": aupro(maps, gt.astype(np.float32), device=device),
        "image_ap": sklearn.metrics.average_precision_score(labels, scores),
        "pixel_ap": sklearn.metrics.average_precision_score(gt.ravel(), maps.ravel()),
    }
