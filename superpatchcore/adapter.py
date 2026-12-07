"""W: MIL feature adapter, trained with image labels only (new in SuperPatchCore).

phi(x) = x + W2 ReLU(W1 x), hidden 512, W2 and its bias initialised to zero (phi = identity at start).
Image score S = mean of the top-k (k = 5) patch distances min_n ||phi(p) - n|| to the normal bank
(subsampled to 8000 patches). Loss = BCE(a S + b, image label) with learnable a, b, plus an
identity anchor ||phi(g) - g||^2 on the good-image patches. 400 steps, Adam lr 1e-4, 8 defect +
8 good images per step. No mask and no patch label is ever used.
"""
import numpy as np
import torch


class ResidualAdapter(torch.nn.Module):
    def __init__(self, dim=1024, hidden=512):
        super().__init__()
        self.fc1 = torch.nn.Linear(dim, hidden)
        self.fc2 = torch.nn.Linear(hidden, dim)
        torch.nn.init.zeros_(self.fc2.weight)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, x):
        return x + self.fc2(torch.relu(self.fc1(x)))


def train_mil_adapter(
    normal_bank,          # [B, D] coreset of the good-image patches
    pos_images,           # list of [P_i, D] patch features of the defect images
    neg_images,           # list of [P_j, D] patch features of the good images
    device,
    seed,
    topk=5,
    steps=400,
    lr=1e-4,
    hidden=512,
    lam_anchor=1.0,
    imgs_per_step=8,
    max_bank_ref=8000,
):
    """Train phi; deterministic under seed (re-seeds the global numpy and torch RNG, as in the paper runs)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    N = torch.from_numpy(np.ascontiguousarray(normal_bank)).float().to(device)
    if len(N) > max_bank_ref:  # subsample the bank the image score is computed against
        sel = torch.randperm(len(N))[:max_bank_ref]
        N = N[sel]

    pos = [torch.from_numpy(np.ascontiguousarray(p)).float() for p in pos_images]
    neg = [torch.from_numpy(np.ascontiguousarray(p)).float() for p in neg_images]

    phi = ResidualAdapter(dim=normal_bank.shape[1], hidden=hidden).to(device)
    opt = torch.optim.Adam(phi.parameters(), lr=lr)
    scale = torch.tensor(1.0, device=device, requires_grad=True)  # learnable scale / bias of the image-score classifier
    bias = torch.tensor(0.0, device=device, requires_grad=True)
    opt.add_param_group({"params": [scale, bias]})
    bce = torch.nn.BCEWithLogitsLoss()

    def image_score(img_feats):
        p = phi(img_feats.to(device))
        d = torch.cdist(p, N).min(1).values  # [P] distance of each patch to the normal bank
        k = min(topk, len(d))
        return d.topk(k).values.mean()

    for _ in range(steps):
        pi = np.random.choice(len(pos), min(imgs_per_step, len(pos)), replace=False)
        ni = np.random.choice(len(neg), min(imgs_per_step, len(neg)), replace=False)
        scores, labels, anchor = [], [], 0.0
        for i in pi:
            scores.append(image_score(pos[i]))
            labels.append(1.0)
        for j in ni:
            scores.append(image_score(neg[j]))
            labels.append(0.0)
            g = neg[j].to(device)
            anchor = anchor + ((phi(g) - g) ** 2).sum(1).mean()
        logits = scale * torch.stack(scores) + bias
        y = torch.tensor(labels, device=device)
        loss = bce(logits, y) + lam_anchor * anchor / len(ni)
        opt.zero_grad()
        loss.backward()
        opt.step()

    phi.eval()
    return phi


def apply_adapter(phi, features_np, device, chunk=8192):
    """Map a numpy feature array through phi (no grad, chunked)."""
    out = []
    with torch.no_grad():
        for i0 in range(0, len(features_np), chunk):
            xb = torch.from_numpy(np.ascontiguousarray(features_np[i0 : i0 + chunk])).float().to(device)
            out.append(phi(xb).cpu().numpy())
    return np.concatenate(out).astype(np.float32)
