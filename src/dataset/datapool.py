import random
from torch.utils.data import Dataset

class Datapool(Dataset):
    """
    Base class for managing pools of labeled and unlabeled samples in active learning.
    Handles transitions between labeled/unlabeled/query pools and provides interface for subclasses.
    """
    def __init__(self, all_ids, mode, task_ind):
        """
        Initialize Datapool.
        Args:
            all_ids (list): All sample IDs in the dataset.
            mode (str): One of 'train', 'val', 'test', or 'query'.
            task_ind (int): Task index for multi-task datasets.
        """
        self.all_ids = all_ids
        self.mode = mode
        self.task_ind =task_ind
        self.query_mode = False
        assert len(list(set(self.all_ids))) == len(self.all_ids), "dataset has duplicated ids"
        self.unlabeled_ids = self.all_ids.copy()
        self.labeled_ids = []
        self.unlabeled_ids_labels = []
        self.labeled_ids_labels = []
        self.sample_ids = self.all_ids.copy()  # default for val and test datapool

    def initialize(self, query_budget: int):
        """
        Randomly initialize labeled pool with query_budget samples.
        Should be called at the start of active learning.
        """
        self.labeled_ids = self.unlabeled_ids[:query_budget]
        self.unlabeled_ids = [id for id in self.all_ids if id not in self.labeled_ids]
        self.unlabeled_ids_labels = [int(self.data[it]["label"][0][self.task_ind]) for it in self.unlabeled_ids]
        self.labeled_ids_labels = [int(self.data[it]["label"][0][self.task_ind]) for it in self.labeled_ids]
    def query_for_label(self, queried_ids: list):
        """
        Move queried IDs to labeled pool and update label lists.
        Args:
            queried_ids (list): IDs to move from unlabeled to labeled pool.
        """
        self.labeled_ids += queried_ids
        self.labeled_ids = list(set(self.labeled_ids))
        self.unlabeled_ids = [id for id in self.all_ids if id not in self.labeled_ids]
        self.unlabeled_ids_labels = [int(self.data[it]["label"][0][self.task_ind]) for it in self.unlabeled_ids]
        self.labeled_ids_labels = [int(self.data[it]["label"][0][self.task_ind]) for it in self.labeled_ids]
        assert len(self.labeled_ids) + len(self.unlabeled_ids) == len(self.all_ids)

    def query(self):
        """
        Set mode to 'query' for unlabeled data querying.
        This prepares the pool for active learning query selection.
        """
        self.query_mode = True
        self.mode = "query"
        print("dataset for querying")
        self.sample_ids = self.unlabeled_ids

    def query_ids(self, list_ids):
        """
        Set sample_ids to provided list for querying.
        Args:
            list_ids (list): IDs to use for querying.
        """
        self.query_mode = True
        self.mode = "query"
        print("dataset for querying")
        self.sample_ids = list_ids

    def train(self):
        """
        Set mode to 'train' for labeled data training.
        Only labeled samples are used for training.
        """
        self.mode = "train"
        self.query_mode = False
        print("dataset for training")
        self.sample_ids = self.labeled_ids

    def __len__(self):
        """
        Return number of samples in current pool (depends on mode).
        """
        return len(self.sample_ids)

    def __getitem__(self, idx):
        """
        Placeholder for sample retrieval. Should be implemented in subclass.
        Args:
            idx (int): Index of sample to retrieve.
        Returns:
            Sample data (to be defined in subclass).
        """
        pass
