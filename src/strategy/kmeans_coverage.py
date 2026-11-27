import numpy as np
from collections import Counter

from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans


class KMeansCoverage:
    """
    Same coverage-greedy sample selection as strategy.selecta.Selecta, but
    clusters with KMeans instead of Leiden. Isolates the clustering-algorithm
    axis of the ablation (kmeans vs Leiden) by holding the selection
    procedure fixed: iteratively pick the centroid-closest point from the
    largest currently-uncovered cluster, where "covered" includes every
    sample labeled in any previous round.
    """

    def __init__(self, features, unlabeled_sample_ids, all_sample_ids, query_budget,
                 n_clusters=None,
                 norm=True,
                 random_state=0,
                 ):
        self.unlabeled_sample_ids = unlabeled_sample_ids
        self.all_sample_ids = all_sample_ids
        self.query_budget = query_budget
        self.random_state = random_state
        self.rel_features = features
        self.n_clusters = n_clusters if n_clusters is not None else query_budget

        if norm:
            self.rel_features = MinMaxScaler().fit_transform(features)

    def construct_clusters(self):
        km = KMeans(n_clusters=self.n_clusters, random_state=self.random_state, n_init=10)
        self.labels = km.fit_predict(self.rel_features)

    def query(self, iteration, add_ids=[]):
        """
        selecting samples using the same greedy coverage algorithm as
        Selecta.query(), with KMeans clusters instead of Leiden partitions.
        """
        nb_cluster = 0
        self.construct_clusters()
        nb_cluster = len(set(self.labels))
        while nb_cluster < self.query_budget:
            self.n_clusters += 1
            self.construct_clusters()
            nb_cluster = len(set(self.labels))

        ids = list(range(0, len(self.all_sample_ids)))
        already_selected = [i for i in ids if self.all_sample_ids[i] not in self.unlabeled_sample_ids]
        already_selected += add_ids
        covered_clusters = list(set(self.labels[already_selected]))
        selected = add_ids
        for i in range(self.query_budget):

            while len(covered_clusters) >= nb_cluster:
                self.n_clusters += 1
                self.construct_clusters()
                nb_cluster = len(set(self.labels))
                covered_clusters = list(set(self.labels[already_selected]))
            uncovered_clusters = [it for it in self.labels if it not in covered_clusters]
            label_counts = Counter(uncovered_clusters)

            biggest_cluster = label_counts.most_common(1)[0]
            biggest_cluster_label, _ = biggest_cluster

            id_cluster = [i for i in ids if self.all_sample_ids[i] if self.labels[i] == biggest_cluster_label]

            centroid = np.mean(self.rel_features[id_cluster, :], axis=0)
            distances = np.linalg.norm(self.rel_features[id_cluster, :] - centroid, axis=1)

            closest_index = np.argmin(distances)

            cur = id_cluster[closest_index]
            already_selected += [cur]
            covered_clusters += [biggest_cluster_label]
            selected.append(cur)

        assert len(selected) == self.query_budget, 'added a different number of samples'
        query_ids = [self.all_sample_ids[i] for i in selected]
        for id in query_ids:
            assert id in self.unlabeled_sample_ids
        return query_ids, self.n_clusters
