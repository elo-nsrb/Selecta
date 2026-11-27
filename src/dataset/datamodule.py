"""
DataModule definitions for SELECTA.
Provides PyTorch Lightning DataModules for multimodal and unimodal datasets.
"""
import pytorch_lightning as pl
from torch.utils.data import DataLoader
from .ehromics import EhrProteomics
from .ehromics_raw import EhrProteomicsRaw
from .ehr import Ehr

class MultiModalDataModule(pl.LightningDataModule):
    """
    DataModule for multimodal datasets (EHR + omics).
    Handles train/val/test splits and DataLoader creation.
    """
    def __init__(self,
                 dataset_cfg,
                 test_only=False,
                 ):
        super().__init__()
        self.dataset_name = dataset_cfg["dataset_name"]
        self.batch_size = dataset_cfg["batch_size"]
        self.drop_last = dataset_cfg["drop_last"]
        self.num_workers = dataset_cfg["num_workers"]
        self.pin_memory = True
        # Select dataset type and initialize datasets
        if self.dataset_name == "ehrproteomics":
            if not test_only:
                self.train_dataset = EhrProteomics(mode="train",
                                        dataset_cfg=dataset_cfg)
                print(len(self.train_dataset))
                self.val_dataset = EhrProteomics(mode="val",
                                        dataset_cfg=dataset_cfg)
            self.test_dataset = EhrProteomics(mode="test",
                                        dataset_cfg=dataset_cfg)
        elif self.dataset_name == "ehrproteomics_raw":
            if not test_only:
                self.train_dataset = EhrProteomicsRaw(mode="train",
                                        dataset_cfg=dataset_cfg)
                print(len(self.train_dataset))
                self.val_dataset = EhrProteomicsRaw(mode="val",
                                        dataset_cfg=dataset_cfg)
            self.test_dataset = EhrProteomicsRaw(mode="test",
                                        dataset_cfg=dataset_cfg)
        elif self.dataset_name == "ehr":
            if not test_only:
                self.train_dataset = Ehr(mode="train",
                                        dataset_cfg=dataset_cfg)
                self.val_dataset = Ehr(mode="val",
                                        dataset_cfg=dataset_cfg)
            self.test_dataset = Ehr(mode="test",
                                        dataset_cfg=dataset_cfg)
        else:
            raise NotImplemented(f"Unsupported dataset: {dataset_name}")

    @property
    def all_ids(self):
        """Return all sample IDs in the training dataset."""
        return self.train_dataset.all_ids

    @property
    def unlabeled_ids(self):
        """Return IDs of unlabeled samples."""
        return self.train_dataset.unlabeled_ids
    @property
    def unlabeled_ids_labels(self):
        """Return labels for unlabeled samples."""
        return self.train_dataset.unlabeled_ids_labels

    @property
    def labeled_ids(self):
        """Return IDs of labeled samples."""
        return self.train_dataset.labeled_ids
    @property
    def labeled_ids_labels(self):
        """Return labels for labeled samples."""
        return self.train_dataset.labeled_ids_labels

    def query_for_label(self, queried_ids):
        """Move queried IDs from unlabeled to labeled pool."""
        self.train_dataset.query_for_label(queried_ids)

    def train_dataloader(self, predict=False) -> DataLoader:
        """
        Return DataLoader for training set.
        If predict=True, set test mode for the dataset.
        """
        self.query_mode=False
        self.train_dataset.train()
        self.train_dataset.mode=="train"
        assert self.train_dataset.mode == "train"
        if predict:
            self.train_dataset.test =True
        else:
            self.train_dataset.test =False
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            drop_last=self.drop_last,
            shuffle=True,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers,
            prefetch_factor=10
        )

    def val_dataloader(self) -> DataLoader:
        """
        Return DataLoader for validation set.
        """
        self.query_mode=False
        assert self.val_dataset.mode != "train"
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            drop_last=self.drop_last,
            num_workers=self.num_workers,
            prefetch_factor=10
        )

    def test_dataloader(self, predict=False) -> DataLoader:
        """
        Return DataLoader for test set.
        If predict=True, set test mode for the dataset.
        """
        self.query_mode=False
        assert self.test_dataset.mode != "train"
        if predict:
            self.test_dataset.test =True
        else:
            self.test_dataset.test =False
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers,
            prefetch_factor=10
        )

    def unlabeled_dataloader(self, batch_size=None, num_workers=None) -> DataLoader:
        """
        Return DataLoader for unlabeled samples.
        """
        self.train_dataset.query()
        assert self.train_dataset.mode != "train"
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size if batch_size is None else batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers if num_workers is None else num_workers,
            prefetch_factor=10
        )

    def splited_unlabeled_dataloader(self, split_size, split_index, batch_size=None, num_workers=None) -> DataLoader:
        """
        Return DataLoader for a split of unlabeled samples.
        """
        self.train_dataset.query()
        num_of_data = len(self.train_dataset.unlabeled_ids)
        num_of_split_data = num_of_data // split_size
        if split_index == (split_size - 1):
            self.train_dataset.sample_ids = self.unlabeled_ids[num_of_split_data * split_index:]
        else:
            self.train_dataset.sample_ids = self.unlabeled_ids[num_of_split_data * split_index: num_of_split_data * (split_index + 1)]
        assert self.train_dataset.mode != "train"
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size if batch_size is None else batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers if num_workers is None else num_workers,
            prefetch_factor=10
        )

    def whole_dataloader(self, query=False, query_ids=None) -> DataLoader:
        """
        Return DataLoader for all samples (optionally queried).
        """
        if query:
            self.train_dataset.query()
        elif query_ids is not None:
            self.train_dataset.query_ids(query_ids)
        else:
            self.train_dataset.sample_ids = self.train_dataset.all_ids
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers,
            prefetch_factor=10
        )

class UniModalDataModule(pl.LightningDataModule):
    """
    DataModule for unimodal datasets (EHR only).
    Handles train/val/test splits and DataLoader creation.
    """
    def __init__(self,
                 dataset_cfg,
                 ):
        super().__init__()
        self.dataset_name = dataset_cfg["dataset_name"]
        self.batch_size = dataset_cfg["batch_size"]
        self.num_workers = dataset_cfg["num_workers"]
        self.pin_memory = True

        if self.dataset_name == "ehr":
            self.train_dataset = Ehr(mode="train",
                                        dataset_cfg=dataset_cfg)
            self.val_dataset = Ehr(mode="val",
                                        dataset_cfg=dataset_cfg)
            self.test_dataset = Ehr(mode="test",
                                        dataset_cfg=dataset_cfg)
        else:
            raise NotImplemented(f"Unsupported dataset: {dataset_name}")

    def train_dataloader(self) -> DataLoader:
        """
        Return DataLoader for training set.
        """
        self.train_dataset.train()
        assert self.train_dataset.mode == "train"
        return DataLoader(
            self.train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers,
            prefetch_factor=10
        )

    def val_dataloader(self) -> DataLoader:
        """
        Return DataLoader for validation set.
        """
        assert self.val_dataset.mode == "val"
        return DataLoader(
            self.val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers
        )

    def test_dataloader(self) -> DataLoader:
        """
        Return DataLoader for test set.
        """
        assert self.test_dataset.mode == "test"
        return DataLoader(
            self.test_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            pin_memory=self.pin_memory,
            num_workers=self.num_workers
        )

