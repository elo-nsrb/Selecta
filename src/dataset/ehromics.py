"""
EhrProteomics dataset class for SELECTA.
Handles loading, preprocessing, filtering, and splitting of EHR + omics data for active learning and deep learning workflows.
"""
import os
import pickle
import pandas as pd
import json
import pathlib
import random
import subprocess as sp
import time
from concurrent import futures

import numpy as np
import torch
from tqdm import tqdm

from dataset import Datapool
from dataset.tabprocessor import TabPreprocessor
import torch.utils.data as data

class EhrProteomics(Datapool):
    """
    Dataset class for EHR + omics data.
    Handles loading, preprocessing, filtering, and splitting for SELECTA.
    Inherits from Datapool for active learning pool management.
    """
    def __init__(self, mode, dataset_cfg):
        """
        Initialize EhrProteomics dataset.
        Args:
            mode (str): 'train', 'val', or 'test'.
            dataset_cfg (dict): Configuration dictionary with file paths and options.
        """
        self.mode = mode
        self.dataset_cfg = dataset_cfg
        self.dataset_root_dir = dataset_cfg["root_dir"]
        self.fold = self.dataset_cfg["fold"]
        fold = str(self.fold)
        self.person_id = self.dataset_cfg["person_id"]
        self.task_cols = self.dataset_cfg["task_cols"]
        self.task = pd.read_csv(self.dataset_cfg["task_csv"])
        self.all_task = self.task.drop("person_id",axis=1).columns.tolist()
        self.all_task = [it.strip() for it in self.all_task]
        tmp = [it.strip() for it in self.task.columns]
        self.task.columns = tmp
        self.task_ind = self.all_task.index(self.task_cols)
        print(self.task_ind)
        print(self.all_task[self.task_ind])
        self.query_mode=False
        self.test = False
        self.augmentation = False

        # Load or preprocess data
        self.data = {}
        ehr_name = self.dataset_cfg["task_csv"].split(".")[0].split("/")[-1]
        path_data = self.dataset_root_dir +"/%s_%s_%s.json"%(mode,fold, ehr_name)

        # If metadata and criteria are provided, filter and update path
        if "metadata_csv" in self.dataset_cfg.keys():
            metadata = pd.read_parquet(self.dataset_cfg["metadata_csv"])
            if "criteria" in self.dataset_cfg.keys():
                criteria = self.dataset_cfg["criteria"]
                metadata = self.filter_dataframe(metadata, criteria)
                tt = list(criteria.values())
                tt = [str(it) for it in tt]
                tt = "_".join(tt)
                path_data = self.dataset_root_dir +"/%s_%s_%s_filter_%s.json"%(mode,fold, ehr_name,tt)


        if os.path.exists(path_data):
            # Load preprocessed data if available
            with open(path_data, 'r') as file:
                self.data = json.load(file)
        else:
            # Otherwise, preprocess and save data
            self.omics = pd.read_parquet(self.dataset_cfg["omics_csv"])
            self.split_csv  = pd.read_csv(self.dataset_cfg["split_csv"])
            # Compute this fold/mode's patient ids before reading ehr_csv, so
            # subclasses with very wide tables can push the row filter down
            # into the parquet read itself instead of materializing every
            # patient just to immediately discard most of them in get_split().
            state_id = self._split_ids(mode)
            self.ehr = self.read_ehr_table(state_id)
            if "metadata_csv" in self.dataset_cfg.keys():
                if "criteria" in self.dataset_cfg.keys():
                    tokeep = metadata[self.person_id].unique()
                    self.ehr = self.ehr[self.ehr[self.person_id].isin(tokeep)]
                    self.task = self.task[self.task[self.person_id].isin(tokeep)]
                    self.omics = self.omics[self.omics[self.person_id].isin(tokeep)]
            self.get_split(mode)
            self.select_ehr_features()
            cont_cols = self.omics.drop(self.person_id, axis=1).columns.tolist()
            self.processor_path = os.path.join(self.dataset_root_dir, "tab_preproc.pkl")
            if mode =="train":
                # Fit and save tabular preprocessor on training data
                tab_preprocessor = TabPreprocessor(
                        continuous_cols=cont_cols,
                        scale = self.dataset_cfg["scale"],
                        impute = self.dataset_cfg["impute"],
                        impute_method = self.dataset_cfg["impute_method"],
                                    )
                print("Preprocess data ...")
                X = tab_preprocessor.fit_transform(self.omics)
                with open(self.processor_path, "wb") as dp:
                        pickle.dump(tab_preprocessor, dp)
            else:
                # Load and apply preprocessor for val/test
                if os.path.exists(self.processor_path):
                    with open(self.processor_path, "rb") as dp:
                        tab_preprocessor = pickle.load(dp)
                else:
                    raise "Tab processor not found"
                X = tab_preprocessor.transform(self.omics)
            self.omics.loc[:, cont_cols] = X
            assert len(self.omics)==len(self.ehr)==len(self.task)==self.omics[self.person_id].nunique()
            for pt in self.omics[self.person_id].unique():
                omi = self.omics[self.omics[self.person_id]==pt].drop(self.person_id, axis=1).values
                rep_ehr = self.ehr[self.ehr[self.person_id]==pt].drop(self.person_id, axis=1).values
                label = self.task[self.task[self.person_id]==pt].drop(self.person_id, axis=1).values
                self.data[str(pt)] = {
                    "label": label.tolist(),
                    "omics": omi.tolist(),
                    "ehr": rep_ehr.tolist()
                }
            with open(path_data, 'w') as file:
                json.dump(self.data, file)

        # Prepare sample ID list and remove unwanted samples
        self.all_ids = list(self.data.keys())
        self.remove_sample()
        self.all_ids.sort()
        print(len(self.all_ids))
        if self.mode == "train":
            random.Random(0).shuffle(self.all_ids)
        # Initialize Datapool parent with sample IDs
        super(EhrProteomics, self).__init__(self.all_ids, self.mode, self.task_ind)



    def select_ehr_features(self):
        """
        Hook for subclasses to filter/select EHR feature columns after
        splitting. No-op by default (MOTOR embeddings use all columns).
        """
        pass

    def _split_ids(self, state):
        """
        Return the list of person_ids belonging to this fold/state
        (train/val/test), asserting no leakage against the rest.
        """
        fold = "fold%s"%str(self.fold)
        split_ = self.split_csv[[self.person_id,fold]]
        state_id = split_[split_[fold]==state][self.person_id].unique().tolist()
        other_id = split_[split_[fold]!=state][self.person_id].unique().tolist()
        assert len(list(set(state_id)&set(other_id)))==0, "person id likage between train, val, test sets"
        return state_id

    def read_ehr_table(self, state_id):
        """
        Hook for subclasses to customize how ehr_csv gets read. Default:
        read the whole file, exactly as before - row filtering to state_id
        still happens afterward in get_split(). Subclasses backed by very
        wide tables (e.g. raw OMOP event counts) can override this to push
        the row filter into the parquet read itself, so the full
        (all-patients) table is never materialized in memory.
        """
        return pd.read_parquet(self.dataset_cfg["ehr_csv"])

    def get_split(self, state):
        """
        Split dataset into train/val/test based on split CSV and fold.
        Args:
            state (str): 'train', 'val', or 'test'.
        """
        print("Creating splits")
        state_id = self._split_ids(state)
        self.ehr = self.ehr[self.ehr[self.person_id].isin(state_id)]
        self.task = self.task[self.task[self.person_id].isin(state_id)]
        self.omics = self.omics[self.omics[self.person_id].isin(state_id)]

    def remove_sample(self):
        """
        Remove samples marked as 'remove' in task CSV.
        """
        toremove = self.task[self.task[self.task_cols]=="remove"][self.person_id].astype(str).tolist()
        print ("number of remove samples is :"+str(len(toremove)))
        print(len(self.all_ids))
        self.all_ids = [it for it in self.all_ids if it not in toremove]
        print(len(self.all_ids))

    def filter_dataframe(self,df, criteria):
        """
        Filters a DataFrame based on a dictionary of criteria.
        Supports lists, ranges, and single values.
        Args:
            df (pd.DataFrame): The DataFrame to filter.
            criteria (dict): Filtering criteria.
        Returns:
            pd.DataFrame: The filtered DataFrame.
        """
        mask = pd.Series(True, index=df.index)
        for col, condition in criteria.items():
            if col not in df.columns:
                continue
            if isinstance(condition, (list, set, tuple)):
                mask &= df[col].isin(condition)
            elif isinstance(condition, tuple) and len(condition) == 2:
                mask &= df[col].between(condition[0], condition[1], inclusive="both")
            else:
                mask &= df[col] == condition
        return df[mask]

    def __len__(self):
        """Return number of samples."""
        return len(self.sample_ids)

    # def augmentation(self, x):
        

    def __getitem__(self, idx):
        """
        Retrieve sample by index.
        Returns EHR tensor, omics tensor, and label. If test/query mode, also returns sample ID.
        Args:
            idx (int): Index of sample to retrieve.
        Returns:
            tuple: (ehr, omics, label) or with sample_id depending on mode.
        """
        sample_id = str(self.sample_ids[idx])
        ehr = torch.from_numpy(np.asarray(self.data[sample_id]["ehr"]).reshape(-1)).to(torch.float32)
        omics = torch.from_numpy(np.asarray(self.data[sample_id]["omics"]).reshape(-1)).to(torch.float32)
        label = self.data[sample_id]["label"][0][self.task_ind]
        if isinstance(label, str):
            label = eval(label)
        label = torch.tensor(label, dtype=torch.long)
        if self.query_mode:
            return ehr, label, int(sample_id)
        elif self.test:
            return ehr, omics, label, int(sample_id)
        else:
            return ehr, omics, label

