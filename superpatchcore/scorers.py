# NearestNeighbourScorer is based on PatchCore (github.com/amazon-science/patchcore-inspection,
# src/patchcore/common.py), Copyright Amazon.com, Inc. or its affiliates, Apache-2.0; modified for
# SuperPatchCore. DualBankScorer and SingleLayerGate are new in SuperPatchCore.
"""Patch scorers.

unsupervised (U)       NearestNeighbourScorer: s(x) = squared L2 distance to the nearest normal-bank patch (PatchCore)
fully supervised (F)   DualBankScorer(gate=True):  s(x) = d_N(x) / (d_A(x) + 1e-10) * sigmoid(g(x))
weakly supervised (W)  DualBankScorer(gate=False): s(x) = d_N(x) / (d_A(x) + 1e-10)
   d_N, d_A = mean of the k_N / k_A nearest squared L2 distances to the normal / anomaly bank,
   g = single-layer neural network on the patch feature, trained on the bank patches (normal bank = 0, anomaly bank = 1).
"""
import numpy as np
import torch
import torch.nn.functional as F

from superpatchcore.common import FaissNN


class NearestNeighbourScorer:
    """U: distance to the single nearest neighbour in the normal bank."""

    def __init__(self, n_nearest_neighbours, nn_method):
        # The search returns n_nearest_neighbours (3, as in the paper runs); only the first is used.
        self.n_nearest_neighbours = n_nearest_neighbours
        self.nn_method = nn_method

    def fit(self, normal_features):
        self.nn_method.fit(normal_features)

    def predict(self, features):
        distances, _ = self.nn_method.run(self.n_nearest_neighbours, features)
        return distances[:, 0]


class SingleLayerGate:
    """Single-layer neural network g(x) = w.x + b on the 1024-d patch feature (one linear layer, sigmoid output).
    Loss: class-balanced binary cross-entropy + L2 penalty on w (strength 1 / (2 C n), C = 1, bias not
    penalised); full-batch L-BFGS, max 2000 iterations. The global torch RNG is left untouched (own seed)."""

    def __init__(self, C=1.0, max_iter=2000, seed=0, device="cpu"):
        self.C, self.max_iter, self.seed = C, max_iter, seed
        self.device = torch.device(device)

    def fit(self, X, y):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        y = torch.as_tensor(y, dtype=torch.float32, device=self.device)
        n = len(y)
        n_pos = y.sum()
        sample_w = torch.where(y > 0, n / (2 * n_pos), n / (2 * (n - n_pos)))  # class-balanced
        cuda = [self.device.index or 0] if self.device.type == "cuda" else []
        with torch.random.fork_rng(devices=cuda):
            torch.manual_seed(self.seed)
            self.net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], 1))
            self.net.to(self.device)
        weights = [p for name, p in self.net.named_parameters() if name.endswith("weight")]
        lam = 1.0 / (2 * self.C * n)  # L2 penalty strength, bias not penalised
        opt = torch.optim.LBFGS(
            self.net.parameters(), max_iter=self.max_iter, history_size=20,
            tolerance_grad=1e-6, line_search_fn="strong_wolfe",
        )

        def closure():
            opt.zero_grad()
            logits = self.net(X).squeeze(1)
            loss = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * sample_w).mean()
            loss = loss + lam * sum((w**2).sum() for w in weights)
            loss.backward()
            return loss

        opt.step(closure)
        self.net.eval()
        return self

    @torch.no_grad()
    def decision_function(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        return self.net(X).squeeze(1).double().cpu().numpy()


class DualBankScorer:
    """F and W: ratio of the distances to the normal and the anomaly bank (F: times the gate)."""

    def __init__(self, k_normal, k_anomaly, device, gate):
        self.k_normal = k_normal
        self.k_anomaly = k_anomaly
        self.device = device
        self.use_gate = gate
        self.gate = None

    def fit(self, normal_features, anomaly_features):
        use_gpu = str(self.device) != "cpu"
        self.normal_nn = FaissNN(on_gpu=use_gpu, num_workers=8)
        self.normal_nn.fit(normal_features)
        self.anomaly_nn = FaissNN(on_gpu=use_gpu, num_workers=8)
        self.anomaly_nn.fit(anomaly_features)
        if self.use_gate:
            X = np.concatenate([normal_features, anomaly_features], axis=0)
            y = np.concatenate([np.zeros(len(normal_features)), np.ones(len(anomaly_features))])
            print("Training the single-layer gate on the bank patches")
            self.gate = SingleLayerGate(device=self.device).fit(X, y)

    @staticmethod
    def _sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -50.0, 50.0)))

    def predict(self, features):
        d_n, _ = self.normal_nn.run(self.k_normal, features)
        d_a, _ = self.anomaly_nn.run(self.k_anomaly, features)
        d_n, d_a = np.mean(d_n, axis=1), np.mean(d_a, axis=1)
        scores = d_n / (d_a + 1e-10)
        scores = np.clip(np.nan_to_num(scores, nan=0.0, posinf=1e10, neginf=0.0), 0, 1e10)
        if self.gate is not None:
            scores = scores * self._sigmoid(self.gate.decision_function(features))
        return scores
