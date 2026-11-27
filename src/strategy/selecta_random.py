"""
Ablation arm for the A1 coupling knockout ("clustering, no ranking"): identical
Leiden clustering to strategy.selecta.Selecta (same graph construction, same
resolution search so cluster count keeps pace with the query budget), but the
per-round pick within the largest uncovered cluster is a uniform-random draw
instead of the centroid-nearest patient. This isolates the coverage-*ranking*
axis of SELECTA's coupling while holding the clustering axis fixed.
"""
import random

import numpy as np

from .selecta import Selecta


class SelectaRandomPick(Selecta):
    """Leiden clusters (Selecta's graph/resolution logic, unchanged) + a
    uniformly random patient from the largest uncovered cluster each round,
    instead of Selecta's centroid-closest patient."""

    def __init__(self, *args, seed=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.rng = random.Random(seed)

    def query(self, iteration, add_ids=[]):
        from collections import Counter

        nb_cluster = 0
        self.construct_graph()
        nb_cluster = len(set(self.labels))
        while nb_cluster < self.query_budget:
            self.resolution += iteration / 10.
            self.construct_graph()
            nb_cluster = len(set(self.labels))

        ids = list(range(0, len(self.all_sample_ids)))
        already_selected = [i for i in ids if self.all_sample_ids[i] not in self.unlabeled_sample_ids]
        already_selected += add_ids
        covered_clusters = list(set(self.labels[already_selected]))
        selected = add_ids
        for i in range(self.query_budget):

            while len(covered_clusters) >= nb_cluster:
                self.resolution += 0.1 / 10.
                self.construct_graph()
                nb_cluster = len(set(self.labels))
                covered_clusters = list(set(self.labels[already_selected]))
            uncovered_clusters = [it for it in self.labels if it not in covered_clusters]
            label_counts = Counter(uncovered_clusters)

            biggest_cluster = label_counts.most_common(1)[0]
            biggest_cluster_label, _ = biggest_cluster

            id_cluster = [i for i in ids if self.all_sample_ids[i] if self.labels[i] == biggest_cluster_label]

            # Only difference from Selecta.query(): random pick, not centroid-nearest.
            cur = self.rng.choice(id_cluster)

            already_selected += [cur]
            covered_clusters += [biggest_cluster_label]
            selected.append(cur)

        assert len(selected) == self.query_budget, 'added a different number of samples'
        query_ids = [self.all_sample_ids[i] for i in selected]
        for id in query_ids:
            assert id in self.unlabeled_sample_ids
        return query_ids, self.resolution
