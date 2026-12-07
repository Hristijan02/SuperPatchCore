# Based on PatchCore (github.com/amazon-science/patchcore-inspection, src/patchcore/sampler.py),
# Copyright Amazon.com, Inc. or its affiliates, Apache-2.0.
# Modified for SuperPatchCore: only the approximate greedy coreset is kept (same code and RNG use).
"""Approximate greedy coreset subsampling (Sener & Savarese 2018, as in PatchCore).

Used for the normal bank (10 %) and the anomaly bank (per-dataset fraction). Uses the global numpy RNG
(10 random starting points) and the global torch RNG (random 128-d projection), so the order of
the calls fixes the result for a given seed.
"""
import numpy as np
import torch
import tqdm


class ApproximateGreedyCoresetSampler:
    def __init__(self, percentage, device, number_of_starting_points=10, dimension_to_project_features_to=128):
        if not 0 < percentage < 1:
            raise ValueError("Percentage value not in (0, 1).")
        self.percentage = percentage
        self.device = device
        self.number_of_starting_points = number_of_starting_points
        self.dimension_to_project_features_to = dimension_to_project_features_to

    def run(self, features):
        """features: numpy [N, D] -> numpy [int(N * percentage), D]"""
        features = torch.from_numpy(features)
        reduced = self._reduce_features(features)
        sample_indices = self._compute_greedy_coreset_indices(reduced)
        return features[sample_indices].cpu().numpy()

    def _reduce_features(self, features):
        """Random linear projection to 128-d (torch default init, global RNG)."""
        if features.shape[1] == self.dimension_to_project_features_to:
            return features
        mapper = torch.nn.Linear(features.shape[1], self.dimension_to_project_features_to, bias=False)
        mapper = mapper.to(self.device)
        return mapper(features.to(self.device))

    @staticmethod
    def _compute_batchwise_differences(matrix_a, matrix_b):
        """Euclidean distances between the rows of a and b."""
        a_times_a = matrix_a.unsqueeze(1).bmm(matrix_a.unsqueeze(2)).reshape(-1, 1)
        b_times_b = matrix_b.unsqueeze(1).bmm(matrix_b.unsqueeze(2)).reshape(1, -1)
        a_times_b = matrix_a.mm(matrix_b.T)
        return (-2 * a_times_b + a_times_a + b_times_b).clamp(0, None).sqrt()

    def _compute_greedy_coreset_indices(self, features):
        number_of_starting_points = np.clip(self.number_of_starting_points, None, len(features))
        start_points = np.random.choice(len(features), number_of_starting_points, replace=False).tolist()

        anchor_distances = self._compute_batchwise_differences(features, features[start_points])
        anchor_distances = torch.mean(anchor_distances, axis=-1).reshape(-1, 1)
        coreset_indices = []
        num_coreset_samples = int(len(features) * self.percentage)

        with torch.no_grad():
            for _ in tqdm.tqdm(range(num_coreset_samples), desc="Subsampling...", leave=False):
                select_idx = torch.argmax(anchor_distances).item()
                coreset_indices.append(select_idx)
                select_distance = self._compute_batchwise_differences(
                    features, features[select_idx : select_idx + 1]  # noqa: E203
                )
                anchor_distances = torch.cat([anchor_distances, select_distance], dim=-1)
                anchor_distances = torch.min(anchor_distances, dim=1).values.reshape(-1, 1)

        return np.array(coreset_indices)
