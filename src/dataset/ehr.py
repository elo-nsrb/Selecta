import os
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
import torch.utils.data as data

class Ehr(data.Dataset):
    # train data : X
    # test data : X

    def __init__(self,
                 mode,
                 dataset_cfg,

                 ):
        super(Ehr, self).__init__()
        assert mode in ["train", "val", "test"]
        self.mode = mode
        self.dataset_cfg = dataset_cfg
        self.dataset_root_dir = dataset_cfg["root_dir"]
        self.fold = self.dataset_cfg["fold"]
        print(self.fold)
        self.person_id = self.dataset_cfg["person_id"]
        self.task = pd.read_csv(self.dataset_cfg["task_csv"])
        self.all_task = self.task.drop("person_id",axis=1).columns.tolist()
        self.all_task = [it.strip() for it in self.all_task]
        tmp = [it.strip() for it in self.task.columns]
        self.task.columns = tmp
        self.task_cols = self.dataset_cfg["task_cols"]
        self.task_ind = self.all_task.index(self.task_cols)
        print(self.all_task[self.task_ind])
        print(self.task_ind)

        #assert self.dataset_root_dir.exists()
        self.data = {}
        ehr_name = self.dataset_cfg["task_csv"].split(".")[0].split("/")[-1]
        path_data = self.dataset_root_dir + f"/{mode}_{self.fold}_{ehr_name}.json"
        if "metadata_csv" in self.dataset_cfg.keys():
            metadata = pd.read_parquet(self.dataset_cfg["metadata_csv"])
            if "criteria" in self.dataset_cfg.keys():
                criteria = self.dataset_cfg["criteria"]
                metadata = self.filter_dataframe(metadata, criteria)
                tt = list(criteria.values())
                tt = [str(it) for it in tt]
                tt = "_".join(tt)
                path_data = self.dataset_root_dir +"/%s_%s_%s_filter_%s.json"%(mode,self.fold, ehr_name,tt)
        print(path_data)
        if os.path.exists(path_data):
            with open(path_data, 'r') as file:
                self.data = json.load(file)
        else:
            self.ehr = pd.read_parquet(self.dataset_cfg["ehr_csv"])
            if "metadata_csv" in self.dataset_cfg.keys():
                if "criteria" in self.dataset_cfg.keys():
                    tokeep = metadata[self.person_id].unique()
                    self.ehr = self.ehr[self.ehr[self.person_id].isin(tokeep)]#.dropna()
                    self.task = self.task[self.task[self.person_id].isin(tokeep)]#.dropna()
            self.split_csv  = pd.read_csv(self.dataset_cfg["split_csv"])
            self.get_split(mode)
            assert len(self.ehr)==len(self.task)==self.ehr[self.person_id].nunique()
            for pt in self.ehr[self.person_id].unique():
                rep_ehr = self.ehr[self.ehr[self.person_id]==pt].drop(self.person_id, axis=1).values
                label = self.task[self.task[self.person_id]==pt].drop(self.person_id, axis=1).values
                self.data[str(pt)] = {
                    "label": label.tolist(),
                    "ehr": rep_ehr.tolist()
                }
            with open(path_data, 'w') as file:
                json.dump(self.data, file)

        self.sample_ids = list(self.data.keys())
        self.remove_sample()
        print(len(self.sample_ids))
        if mode == "train":
            random.Random(0).shuffle(self.sample_ids)
        self.test = False


    def remove_sample(self):
        toremove = self.task[self.task[self.task_cols]=="remove"][self.person_id].astype(str).tolist()
        print(len(self.sample_ids))
        print ("number of remove samples is :"+str(len(toremove)))
        self.sample_ids = [it for it in self.sample_ids if it not in toremove]# !="remove"]
        #self.sample_ids = [it for it in self.sample_ids if self.data[it]["label"][0][self.task_ind]  not in [0,1]]# !="remove"]
        print(len(self.sample_ids))
        #__import__('ipdb').set_trace()


    def get_split(self, state):
        print("Creating splits")
        fold = "fold%s"%str(self.fold)
        print(fold)
        if fold in self.split_csv.columns.tolist():
            split_ = self.split_csv[[self.person_id,fold]]
            state_id = split_[split_[fold]==state][self.person_id].unique().tolist()
            other_id = split_[split_[fold]!=state][self.person_id].unique().tolist()
            assert len(list(set(state_id)&set(other_id)))==0, "person id likage between train, val, test sets"
            self.ehr = self.ehr[self.ehr[self.person_id].isin(state_id)]#.dropna()
            self.task = self.task[self.task[self.person_id].isin(state_id)]#.dropna()
        else:
            raise fold + 'not found'

    def filter_dataframe(self,df, criteria):
        """
        Filters a DataFrame based on a dictionary of criteria.

        Parameters:
        df (pd.DataFrame): The DataFrame to filter.
        criteria (dict): A dictionary where keys are column names and values are:
        - a single value
        - a list of values
        - a tuple specifying a range (min, max)

        Returns:
        pd.DataFrame: The filtered DataFrame.
        """
        mask = pd.Series(True, index=df.index)  # Start with all True

        for col, condition in criteria.items():
            if col not in df.columns:
                continue  # Skip if column does not exist in the DataFrame

            if isinstance(condition, (list, set, tuple)):  # List or set of values
                mask &= df[col].isin(condition)
            elif isinstance(condition, tuple) and len(condition) == 2:  # Range (min, max)
                mask &= df[col].between(condition[0], condition[1], inclusive="both")
            else:  # Single value
                mask &= df[col] == condition

        return df[mask]


    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        """

        :param idx:
        :return:
            frames: size(channels=3, frames=10, H=224, W=224)
            sepctrograms: size(3, 257, 626)
            label: size()
        """
        sample_id = str(self.sample_ids[idx])
        ehr = torch.from_numpy(np.asarray(self.data[sample_id]["ehr"]).reshape(-1)).to(torch.float32)
        label = torch.tensor(int(self.data[sample_id]["label"][0][self.task_ind]), dtype=torch.long)
        if self.test:
            return ehr, label, int(sample_id)
        else:
            return ehr, label

    def train(self):
        # prepare labeled queried data index for model training
        self.mode = "train"
        print("dataset for training")

