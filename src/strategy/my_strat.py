#part of the code has been taken from https://github.com/MiqG/leiden_clustering/blob/main/leiden_clustering/LeidenClustering.py
import numpy as np
import pandas as pd
from collections import Counter

import torch
from sklearn.preprocessing import MinMaxScaler
from umap.umap_ import nearest_neighbors
import leidenalg
#from scanpy.neighbors import _compute_connectivities_umap
from scanpy._utils import get_igraph_from_adjacency
import warnings
from scipy.sparse import issparse, coo_matrix, csr_matrix


def _get_sparse_matrix_from_indices_distances_umap(knn_indices, knn_dists, n_obs, n_neighbors):
    rows = np.zeros((n_obs * n_neighbors), dtype=np.int64)
    cols = np.zeros((n_obs * n_neighbors), dtype=np.int64)
    vals = np.zeros((n_obs * n_neighbors), dtype=np.float64)

    for i in range(knn_indices.shape[0]):
        for j in range(n_neighbors):
            if knn_indices[i, j] == -1:
                continue  # We didn't get the full knn for i
            if knn_indices[i, j] == i:
                val = 0.0
            else:
                val = knn_dists[i, j]

            rows[i * n_neighbors + j] = i
            cols[i * n_neighbors + j] = knn_indices[i, j]
            vals[i * n_neighbors + j] = val

    result = coo_matrix((vals, (rows, cols)),
                  shape=(n_obs, n_obs))
    result.eliminate_zeros()
    return result.tocsr()



def _compute_connectivities_umap(
    knn_indices, knn_dists,
    n_obs, n_neighbors, 
    set_op_mix_ratio=1.0,
    local_connectivity=1.0,
):
    """\
    This is from umap.fuzzy_simplicial_set [McInnes18]_.

    Given a set of data X, a neighborhood size, and a measure of distance
    compute the fuzzy simplicial set (here represented as a fuzzy graph in
    the form of a sparse matrix) associated to the data. This is done by
    locally approximating geodesic distance at each point, creating a fuzzy
    simplicial set for each such point, and then combining all the local
    fuzzy simplicial sets into a global one via a fuzzy union.
    """
    with warnings.catch_warnings():
        # umap 0.5.0
        warnings.filterwarnings("ignore", message=r"Tensorflow not installed")
        from umap.umap_ import fuzzy_simplicial_set

    X = coo_matrix(([], ([], [])), shape=(n_obs, 1))
    connectivities = fuzzy_simplicial_set(
        X,
        n_neighbors,
        None,
        None,
        knn_indices=knn_indices,
        knn_dists=knn_dists,
        set_op_mix_ratio=set_op_mix_ratio,
        local_connectivity=local_connectivity,
    )

    if isinstance(connectivities, tuple):
        # In umap-learn 0.4, this returns (result, sigmas, rhos)
        connectivities = connectivities[0]

    distances = _get_sparse_matrix_from_indices_distances_umap(
        knn_indices, knn_dists, n_obs, n_neighbors
    )

    return distances, connectivities.tocsr()


def _get_sparse_matrix_from_indices_distances_numpy(indices, distances, n_obs, n_neighbors):
    n_nonzero = n_obs * n_neighbors
    indptr = np.arange(0, n_nonzero + 1, n_neighbors)
    D = csr_matrix((
        distances.copy().ravel(),  # copy the data, otherwise strange behavior here
        indices.copy().ravel(),
        indptr,
    ), shape=(n_obs, n_obs))
    D.eliminate_zeros()
    return D


def _get_indices_distances_from_sparse_matrix(D, n_neighbors: int):
    indices = np.zeros((D.shape[0], n_neighbors), dtype=int)
    distances = np.zeros((D.shape[0], n_neighbors), dtype=D.dtype)
    n_neighbors_m1 = n_neighbors - 1
    for i in range(indices.shape[0]):
        neighbors = D[i].nonzero()  # 'true' and 'spurious' zeros
        indices[i, 0] = i
        distances[i, 0] = 0
        # account for the fact that there might be more than n_neighbors
        # due to an approximate search
        # [the point itself was not detected as its own neighbor during the search]
        if len(neighbors[1]) > n_neighbors_m1:
            sorted_indices = np.argsort(D[i][neighbors].A1)[:n_neighbors_m1]
            indices[i, 1:] = neighbors[1][sorted_indices]
            distances[i, 1:] = D[i][
                neighbors[0][sorted_indices], neighbors[1][sorted_indices]]
        else:
            indices[i, 1:] = neighbors[1]
            distances[i, 1:] = D[i][neighbors]
    return indices, distances

class SmartCluster:
    def __init__(self, features,  unlabeled_sample_ids, all_sample_ids, query_budget,
                 resolution=0.1,
                 n_neighbors = 3,
                 norm=True,
                 nn_kws={
                    "metric": "cosine",
                    "metric_kwds": {},
                    "angular": False,
                    "random_state": 0,
                },
                 partition_type=leidenalg.RBConfigurationVertexPartition,
                 leiden_kws={"n_iterations": -1, "seed": 0},
                 ):

        self.unlabeled_sample_ids = unlabeled_sample_ids
        self.all_sample_ids = all_sample_ids
        self.query_budget = query_budget
        self.nn_kws = nn_kws
        self.partition_type = partition_type
        self.leiden_kws = leiden_kws
        self.rel_features = features
        self.n_neighbors = n_neighbors
        self.resolution = resolution

        if norm:
            self.rel_features = MinMaxScaler().fit_transform(features)
       
        

    def construct_graph(self):
        
        knn_indices, knn_dists, forest = nearest_neighbors( self.rel_features, 
                                                           n_neighbors= self.n_neighbors,
                                                           **self.nn_kws)

        # compute connectivities
        distances, connectivities = _compute_connectivities_umap(
            knn_indices, knn_dists, self.rel_features.shape[0], self.n_neighbors,
        )

        # use connectivites as adjacency matrix to get igraph
        G = get_igraph_from_adjacency(connectivities, directed=True)

        # run leiden on graph
        self.leiden_kws["weights"] = np.array(G.es["weight"]).astype(np.float64)

        partition = leidenalg.find_partition(G, self.partition_type,
                                             resolution_parameter=self.resolution,
                                             **self.leiden_kws)
        labels = np.array(partition.membership)
        
        self.labels = labels

    def query(self, iteration, add_ids=[]):
        """
        selecting samples using the greedy algorithm.
        iteratively:
        - removes incoming edges to all covered samples
        - selects the sample high the highest out degree (covers most new samples)

        """
        nb_cluster = 0
        self.construct_graph()
        nb_cluster = len(set(self.labels))
        while nb_cluster<self.query_budget:
            self.resolution += iteration/10.
            print(f'New resolution is {self.resolution}')
            self.construct_graph()
            nb_cluster = len(set(self.labels))
        
        
        ##remove already covered clusters
        
        ids = list(range(0, len(self.all_sample_ids)))
        already_selected = [i for i in ids if self.all_sample_ids[i] not in self.unlabeled_sample_ids]
        already_selected += add_ids 
        covered_clusters = list(set(self.labels[already_selected]))
        selected = add_ids
        for i in range(self.query_budget):
        
            while len(covered_clusters) >= nb_cluster:
                self.resolution += 0.1/10.
                #print(f'OK OK New resolution is {self.resolution}')
                self.construct_graph()
                nb_cluster = len(set(self.labels))
                covered_clusters = list(set(self.labels[already_selected]))
            uncovered_clusters = [it for it in self.labels if it not in covered_clusters]
            #uncovered_labels = [item for idx, item in enumerate(self.labels) if idx not in already_selected]
            label_counts = Counter(uncovered_clusters)

            # Find the cluster with the maximum size
            biggest_cluster = label_counts.most_common(1)[0]  # Returns a tuple (label, count)

            # Extract the label and size of the biggest cluster
            biggest_cluster_label,_ = biggest_cluster

            #get centroid
            id_cluster = [i for i in ids if self.all_sample_ids[i] if self.labels[i]==biggest_cluster_label]
            
            centroid = np.mean(self.rel_features[id_cluster,:], axis=0)
            # Compute distances from each vector to the centroid
            distances = np.linalg.norm(self.rel_features[id_cluster,:] - centroid, axis=1)
            
            # Find the index of the closest vector
            closest_index = np.argmin(distances)

            cur = id_cluster[closest_index]
            already_selected += [cur]
            covered_clusters += [biggest_cluster_label]
            selected.append(cur)


        assert len(selected) == self.query_budget, 'added a different number of samples'
        # activeSet = self.relevant_indices[selected]
        # remainSet = np.array(sorted(list(set(self.uSet) - set(activeSet))))
        query_ids = [self.all_sample_ids[i] for i in selected]
        for id in query_ids:
            assert id in self.unlabeled_sample_ids
        # print(f'Finished the selection of {len(activeSet)} samples.')
        # print(f'Active set is {activeSet}')
        return query_ids, self.resolution
