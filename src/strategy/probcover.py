import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler

class ProbCover:
    def __init__(self, features,  unlabeled_sample_ids, all_sample_ids, query_budget, delta=0.1, norm=False):

        self.unlabeled_sample_ids = unlabeled_sample_ids
        self.all_sample_ids = all_sample_ids
        self.query_budget = query_budget
        self.delta = delta
        self.rel_features = features
        if norm:
            self.rel_features = MinMaxScaler().fit_transform(features)
        self.graph_df = self.construct_graph()

    def construct_graph(self, batch_size=500):
        """
        creates a directed graph where:
        x->y iff l2(x,y) < delta.

        represented by a list of edges (a sparse matrix).
        stored in a dataframe
        """
        xs, ys, ds = [], [], []
        print(f'Start constructing graph using delta={self.delta}')
        # distance computations are done in GPU
        cuda_feats = torch.tensor(self.rel_features).cuda()
        #for i in range(len(self.rel_features) // batch_size):
            # distance comparisons are done in batches to reduce memory consumption
        cur_feats = cuda_feats#[i * batch_size: (i + 1) * batch_size]
        dist = torch.cdist(cur_feats, cuda_feats)
        mask = dist < self.delta
            # saving edges using indices list - saves memory.
        x, y = mask.nonzero().T
        # xs.append(x.cpu() + batch_size * i)
        # ys.append(y.cpu())
        # ds.append(dist[mask].cpu())

        # xs = torch.cat(xs).numpy()
        # ys = torch.cat(ys).numpy()
        # ds = torch.cat(ds).numpy()
        xs = x.cpu().numpy()
        ys = y.cpu().numpy()
        ds = dist[mask].cpu().numpy()

        df = pd.DataFrame({'x': xs, 'y': ys, 'd': ds})
        print(f'Finished constructing graph using delta={self.delta}')
        print(f'Graph contains {len(df)} edges.')
        return df

    def query(self):
        """
        selecting samples using the greedy algorithm.
        iteratively:
        - removes incoming edges to all covered samples
        - selects the sample high the highest out degree (covers most new samples)

        """
        print(f'Start selecting {self.query_budget} samples.')
        selected = []
        # removing incoming edges to all covered samples from the existing labeled set
        ids = list(range(0, len(self.all_sample_ids)))
        already_selected = [i for i in ids if self.all_sample_ids[i] not in self.unlabeled_sample_ids]
        edge_from_seen = np.isin(self.graph_df.x, already_selected)
        covered_samples = self.graph_df.y[edge_from_seen].unique()
        cur_df = self.graph_df[(~np.isin(self.graph_df.y, covered_samples))]
        for i in range(self.query_budget):
            coverage = len(covered_samples) / len(self.all_sample_ids)
            # selecting the sample with the highest degree
            degrees = np.bincount(cur_df.x, minlength=len(self.all_sample_ids))
            print(f'Iteration is {i}.\tGraph has {len(cur_df)} edges.\tMax degree is {degrees.max()}.\tCoverage is {coverage:.3f}')
            degrees[already_selected]=-1
            cur = degrees.argmax()
            # cur = np.random.choice(degrees.argsort()[::-1][:5]) # the paper randomizes selection

            # removing incoming edges to newly covered samples
            new_covered_samples = cur_df.y[(cur_df.x == cur)].values
            assert len(np.intersect1d(covered_samples, new_covered_samples)) == 0, 'all samples should be new'
            cur_df = cur_df[(~np.isin(cur_df.y, new_covered_samples))]

            covered_samples = np.concatenate([covered_samples, new_covered_samples])
            selected.append(cur)

        assert len(selected) == self.query_budget, 'added a different number of samples'
        # activeSet = self.relevant_indices[selected]
        # remainSet = np.array(sorted(list(set(self.uSet) - set(activeSet))))
        query_ids = [self.all_sample_ids[i] for i in selected]
        for id in query_ids:
            assert id in self.unlabeled_sample_ids
        # print(f'Finished the selection of {len(activeSet)} samples.')
        # print(f'Active set is {activeSet}')
        return query_ids
