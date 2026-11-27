

# --- Imports ---
import argparse
import numpy as np
import torch
import pytorch_lightning as pl
import pathlib
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from dataset import *  # Data loading and preprocessing
from model import *    # Model definitions
from pytorch_lightning.callbacks import LearningRateMonitor, EarlyStopping, ModelCheckpoint
from strategy import * # Active learning strategies
from exp import *      # Experiment logic
import os
import pandas as pd
from collections import OrderedDict
from utils import load_config, save_label_ids, concat_tensors_from_prediction
import time
import shutil
import pprint
import torch.nn as nn
from utils.custom_callback import BatchAccumulatedMetricsCallback
from sklearn.metrics import f1_score, average_precision_score

# --- Metrics storage ---
AL_METRICS = OrderedDict()

# --- Model registry ---
MODEL = {
    "eomodel": EOModel,
    "eomodel_retro": EOModel_retro,
    "ehrmodel": EhrModel,
    "eomodel_cohort": EOModel_cohort,
    "eomodel_retor": EOModel_retro,
    "eomodel_omics": EOModel_OMICS,
    "eomodel_LN": EOModel_LN,
    "ehrmodel_LN": EhrModel_LN,
    "eomodel_cohort_LN": EOModel_cohort_LN,
    "eomodel_omics_LN": EOModel_OMICS_LN,
    "omics_cohort": OmicsModel_cohort
}

def load_previous_labeled_ids(current_round, last_round_logging_path):
    """
    Load previously labeled sample IDs from file for a given round.
    Returns empty list for round 0.
    """
    if current_round == 0:
        return []
    else:
        with open(last_round_logging_path / "label.txt", "r") as file:
            lines = file.readlines()
            labeled_ids = [str(line).rstrip() for line in lines]
        return labeled_ids

def get_queries(config, experiment, datamodule, strategy,
               labeled_ids, unlabeled_ids, labeled_indices, unlabeled_indices,
               query_budget, current_round, multi_label, initial_query_budget,
               task_model_logging_path, class_num, tb_logger, labeled_ids_labels,
               warmup=0, m1_name="EHR", m2_name="Omics", mini_batch=1, align=False, group="control"):
    """
    Main function to select query samples for active learning.
    Handles different strategies, prediction, and sampling methods.
    Returns queried sample IDs and updated config.
    """
    initialization = config["initialization_strategy"]
    if strategy == "SELECTA":
        initialization = "SELECTA"
    if strategy == "SELECTA2":
        initialization = "SELECTA2"
    if current_round == 0:
        query_budget = initial_query_budget

    # Random sampling for warmup or if not enough unlabeled samples
    if (current_round <= warmup and (initialization == "random" or strategy == "random")) or (len(unlabeled_ids) <= query_budget):
        sampling_method = RandomSampling(unlabeled_ids)
        query_ids = sampling_method.query(query_budget)
    elif strategy == "random":
        sampling_method = RandomSampling(unlabeled_ids)
        query_ids = sampling_method.query(query_budget)
    else:
        # Create Pytorch Lightning Trainer for prediction
        prediction_trainer = Trainer(
            enable_checkpointing=False,
            default_root_dir=config['save_dir'],
            max_epochs=1,
            devices=[config["trainer_params"]["devices"][0]],
            accelerator="gpu",
            logger=False,
            deterministic=True,
        )  # only use one GPU

        # Create dataloader for querying
        all_ids = np.concatenate([labeled_ids, unlabeled_ids])
        all_indices = np.arange(len(all_ids))
        if strategy in ["dcom", "gcn", "uncertain_gcn", "kgreedycenter", "coreset",
                       "dcomMM", "gcnMM", "uncertain_gcnMM", "kgreedycenterMM", "coresetMM",
                       "dcomM2", "gcnM2", "uncertain_gcnM2", "kgreedycenterM2", "coresetM2",
                       "SELECTA", "SELECTA2", "kmeans_coverage", "selecta_random_pick"]:
            query_dataloader = datamodule.whole_dataloader(query_ids=all_ids)
        elif "bald" in strategy:
            experiment.mc_iteration = 10
            query_dataloader = datamodule.unlabeled_dataloader()
        else:
            query_dataloader = datamodule.unlabeled_dataloader()

        # Predict features and logits for querying
        if current_round > 0:
            if not align:
                checkpoint = torch.load(str(task_model_logging_path), map_location="cpu")
                experiment.load_state_dict(checkpoint['state_dict'], strict=False)  # This bypasses the `Unexpected keys` error
                predict_results = prediction_trainer.predict(
                    experiment,
                    dataloaders=query_dataloader,
                    ckpt_path=str(task_model_logging_path)
                )
            else:
                predict_results = prediction_trainer.predict(
                    experiment,
                    dataloaders=query_dataloader,
                    ckpt_path=str(task_model_logging_path)
                )
        else:
            predict_results = prediction_trainer.predict(
                experiment,
                dataloaders=query_dataloader,
            )

        # Extract prediction tensors
        if align or strategy == "bmmal":
            m1_probs, m2_probs, mm_probs, z1, z2, zm, \
            contribution_m1, contribution_m2, \
            delta_m1, delta_m2, delta_m1_logits, \
            delta_m2_logits, labels, sample_ids = concat_tensors_from_prediction(predict_results)
        else:
            m1_probs, z1, labels, sample_ids = concat_tensors_from_prediction(predict_results)

        # Handle index slicing for different strategies
        if "bald" in strategy:
            m1_probs = m1_probs[:, unlabeled_indices, :]
            if align:
                mm_probs = mm_probs[:, unlabeled_indices, :]
                m2_probs = m2_probs[:, unlabeled_indices, :]
        elif strategy not in ["dcom", "gcn", "uncertain_gcn", "kgreedycenter", "coreset",
                             "dcomMM", "gcnMM", "uncertain_gcnMM", "kgreedycenterMM", "coresetMM",
                             "dcomM2", "gcnM2", "uncertain_gcnM2", "kgreedycenterM2", "coresetM2",
                             "SELECTA", "SELECTA2", "kmeans_coverage", "selecta_random_pick"]:
            m1_probs = m1_probs[unlabeled_indices, :]
            z1 = z1[unlabeled_indices, :]
            if align:
                mm_probs = mm_probs[unlabeled_indices, :]
                m2_probs = m2_probs[unlabeled_indices, :]
                z2 = z2[unlabeled_indices, :]
                zm = zm[unlabeled_indices, :]

        # querying

        if strategy == "bmmal" and current_round>warmup:

            contribution_m1 = contribution_m1.gather(1, torch.argmax(mm_probs, dim=-1, keepdim=True))
            contribution_m2 = contribution_m2.gather(1, torch.argmax(mm_probs, dim=-1, keepdim=True))

            m1_strong_mask = contribution_m1 > contribution_m2
            m2_strong_mask = contribution_m2 >= contribution_m1

            scale_m1 = torch.empty_like(contribution_m1)
            scale_m2 = torch.empty_like(contribution_m2)

            scale_m1[m1_strong_mask] = 1
            scale_m1[m2_strong_mask] = 1 - (contribution_m2[m2_strong_mask] - contribution_m1[m2_strong_mask])

            scale_m2[m2_strong_mask] = 1
            scale_m2[m1_strong_mask] = 1 - (contribution_m1[m1_strong_mask] - contribution_m2[m1_strong_mask])

            tb_logger.experiment.add_scalar(f"Scale/{m1_name}_al_m1_strong",
                                            scale_m1[m1_strong_mask].mean(), current_round)
            tb_logger.experiment.add_scalar(f"Scale/{m1_name}_al_m2_strong",
                                            scale_m1[m2_strong_mask].mean(), current_round)

            tb_logger.experiment.add_scalar(f"Scale/{m2_name}_al_m1_strong",
                                            scale_m2[m1_strong_mask].mean(), current_round)
            tb_logger.experiment.add_scalar(f"Scale/{m2_name}_al_m2_strong",
                                            scale_m2[m2_strong_mask].mean(), current_round)

            sampling_method = BMMAL(unlabeled_ids,
                                    device=f"cuda:{config['trainer_params']['devices'][0]}")
            query_ids = sampling_method.query(
                n=query_budget, unimodal_z=[z1, z2],
                unimodal_probs=[mm_probs, mm_probs],
                unimodal_contributions=[scale_m1, scale_m2],
                num_classes=class_num,
                mm_probs=mm_probs,
                multilabel=multi_label)

        elif (strategy == "entropy" and current_round>warmup) or (current_round <= warmup and initialization=="entropy"): # or (len(labeled_indices) <= config["al_params"]["minimun_labeled"] and strategy != "dcom"):
            sampling_method = EntropySampling(unlabeled_ids, multilabel=multi_label)
            query_ids = sampling_method.query(query_budget, m1_probs)
        elif (strategy == "kmeans" and current_round>warmup) or (current_round <= warmup and initialization=="kmeans"):
            sampling_method = KMeansSampling(unlabeled_ids)
            query_ids = sampling_method.query(query_budget, query_budget, z1)
        elif (strategy == "kmeans_coverage" and current_round>warmup) or (current_round <= warmup and initialization=="kmeans_coverage"):
            sampling_method = KMeansCoverage(z1, unlabeled_ids, all_ids, query_budget,
                    n_clusters=config["al_params"][group].get("kmeans_coverage_n_clusters", query_budget))
            query_ids, n_clusters = sampling_method.query(current_round, add_ids=[])
            config["al_params"][group]["kmeans_coverage_n_clusters"] = n_clusters
        elif (strategy == "selecta_random_pick" and current_round>warmup) or (current_round <= warmup and initialization=="selecta_random_pick"):
            # A1 coupling-ablation arm: "clustering, no ranking" -- identical Leiden
            # clustering to SELECTA (same starting resolution key, leiden_resolution4,
            # so the two arms only differ in the pick step), random pick per cluster
            # instead of centroid-nearest.
            sampling_method = SelectaRandomPick(z1, unlabeled_ids, all_ids, query_budget,
                    resolution=config["al_params"][group]["leiden_resolution4"],
                     n_neighbors = 3,
                    norm=True,
                    seed=config.get("seed", 0))
            query_ids, resolution =sampling_method.query(current_round,add_ids=[])
            config["al_params"][group]["leiden_resolution4"] = resolution
        elif (strategy =="SELECTA" and current_round>warmup) or (current_round <= warmup and initialization=="SELECTA"):
            sampling_method = Selecta(z1, unlabeled_ids, all_ids, query_budget,
                    resolution=config["al_params"][group]["leiden_resolution4"],
                     n_neighbors = 3,
                    norm=True)
            query_ids, resolution =sampling_method.query(current_round,add_ids=[])
            config["al_params"][group]["leiden_resolution4"] = resolution
        elif (strategy =="SELECTA2" and current_round>warmup) or (current_round <= warmup and initialization=="SELECTA2"):
            sampling_method = Selecta(z1, unlabeled_ids, all_ids, query_budget,
                    resolution=config["al_params"][group]["leiden_resolution5"],
                     n_neighbors = 3,
                    norm=True)
            query_ids, resolution =sampling_method.query(current_round,add_ids=[])
            config["al_params"][group]["leiden_resolution5"] = resolution
        elif "dcom" in strategy and current_round>warmup:
            if "M2" in strategy:
                probs =m2_probs
                zz=z2
            elif "MM" in strategy:
                probs =mm_probs
                zz=zm
            else:
                probs =m1_probs
                zz=z1
            sampling_method = DCoM(zz, unlabeled_ids, all_ids,
                                query_budget,
                                 config["al_params"][group]["delta_avg_lst"],
                                config["al_params"][group]["max_delta"]
                                )
            pseudo_labels = torch.max(probs,1).values.cpu().numpy()
            labels =labels.cpu().numpy()
            delta_lst = config["al_params"][group]["delta_avg_lst"]
            delta_lst[
                    -1 * query_budget:] = sampling_method.new_centroids_deltas(labels[:len(labeled_ids)],
                                                                          pseudo_labels=pseudo_labels,
                                                                          budget=query_budget,
                                                                          all_labels=labels,
                                                delta_resolution=config["al_params"][group]["delta_resolution"],
                                                    #batch_size=config["al_params"]["batch_size"]
                                                            )

            delta_lst_float = [float(delta) for delta in delta_lst]
            config["al_params"][group]["delta_avg_lst"].append(np.average(delta_lst_float))
            config["al_params"][group]["delta_std_lst"].append(np.std(delta_lst_float))
            query_ids = sampling_method.query( probs, k=50, a=0.8)
        elif strategy == "entropyM2" and current_round>warmup:
            sampling_method = EntropySampling(unlabeled_ids, multilabel=multi_label)
            query_ids = sampling_method.query(query_budget, m2_probs)

        elif strategy == "entropyMM" and current_round>warmup:
            sampling_method = EntropySampling(unlabeled_ids, multilabel=multi_label)
            query_ids = sampling_method.query(query_budget, mm_probs)
        elif strategy == "gcnMM" and current_round>warmup:
            sampling_method = GCNSampling(unlabeled_sample_ids=unlabeled_ids, all_sample_ids=all_ids,
                                          device=f"cuda:{config['trainer_params']['devices'][0]}", method="CoreGCN")
            query_ids = sampling_method.query(query_budget, zm)
        elif strategy == "gcn" and current_round>warmup:
            sampling_method = GCNSampling(unlabeled_sample_ids=unlabeled_ids, all_sample_ids=all_ids,
                                          device=f"cuda:{config['trainer_params']['devices'][0]}", method="CoreGCN")
            query_ids = sampling_method.query(query_budget, z1)
        elif strategy == "gcnM2" and current_round>warmup:
            sampling_method = GCNSampling(unlabeled_sample_ids=unlabeled_ids, all_sample_ids=all_ids,
                                          device=f"cuda:{config['trainer_params']['devices'][0]}", method="CoreGCN")
            query_ids = sampling_method.query(query_budget, z2)
        elif strategy == "uncertain_gcnMM" and current_round>warmup:
            sampling_method = GCNSampling(unlabeled_sample_ids=unlabeled_ids, all_sample_ids=all_ids,
                                          device=f"cuda:{config['trainer_params']['devices'][0]}",
                                          method="UncertainGCN")
            query_ids = sampling_method.query(query_budget, zm)
        elif strategy == "uncertain_gcnM2" and current_round>warmup:
            sampling_method = GCNSampling(unlabeled_sample_ids=unlabeled_ids, all_sample_ids=all_ids,
                                          device=f"cuda:{config['trainer_params']['devices'][0]}",
                                          method="UncertainGCN")
            query_ids = sampling_method.query(query_budget, z2)
        elif (strategy == "uncertain_gcn" and current_round>warmup) or (current_round <= warmup and initialization=="uncertain_gcn"):
            sampling_method = GCNSampling(unlabeled_sample_ids=unlabeled_ids, all_sample_ids=all_ids,
                                          device=f"cuda:{config['trainer_params']['devices'][0]}",
                                          method="UncertainGCN")
            query_ids = sampling_method.query(query_budget, z1)
        elif strategy == "deepfool" and current_round>warmup:
            experiment.load_state_dict(torch.load(task_model_logging_path)["state_dict"])
            if experiment.model.mm_classifier.__class__.__name__ == "ClassifierSum":
                clf = nn.Linear(zm.size(1), class_num)
                clf.weight.data[:, :z1.size(1)] = experiment.model.m1_classifiter.fc.weight.data
                clf.weight.data[:, z1.size(1):] = experiment.model.m2_classifiter.fc.weight.data
                clf.bias.data.fill_(0.)
                clf.bias.data += experiment.model.m1_classifiter.fc.bias.data
                clf.bias.data += experiment.model.m2_classifiter.fc.bias.data
                sampling_method = AdversarialDeepFool(unlabeled_ids, clf, max_iter=1)
            else:
                sampling_method = AdversarialDeepFool(unlabeled_ids, experiment.model.mm_classifier, max_iter=1)
            query_ids = sampling_method.query(query_budget, zm)
        elif strategy == "bald" and current_round>warmup:
            sampling_method = BALD(unlabeled_ids)
            query_ids = sampling_method.query(query_budget, m1_probs, multilabel=multi_label)
        elif strategy == "baldMM" and current_round>warmup:
            sampling_method = BALD(unlabeled_ids)
            query_ids = sampling_method.query(query_budget, mm_probs, multilabel=multi_label)
        elif strategy == "baldM2" and current_round>warmup:
            sampling_method = BALD(unlabeled_ids)
            query_ids = sampling_method.query(query_budget, m2_probs, multilabel=multi_label)
        elif strategy == "badge" and current_round>warmup:
            sampling_method = BADGE(unlabeled_ids,
                                    device=f"cuda:{config['trainer_params']['devices'][0]}")
            query_ids = sampling_method.query(query_budget, z1, m1_probs, class_num, multilabel=multi_label)
        elif strategy == "badgeMM" and current_round>warmup:
            sampling_method = BADGE(unlabeled_ids,
                                    device=f"cuda:{config['trainer_params']['devices'][0]}")
            query_ids = sampling_method.query(query_budget, zm, mm_probs, class_num, multilabel=multi_label)
        elif strategy == "badgeM2" and current_round>warmup:
            sampling_method = BADGE(unlabeled_ids,
                                    device=f"cuda:{config['trainer_params']['devices'][0]}")
            query_ids = sampling_method.query(query_budget, z2, m2_probs, class_num, multilabel=multi_label)
        elif strategy == "coreset" and current_round>warmup:
            device = f"cpu"
            sampling_method = KCenterGreedy(unlabeled_ids, all_ids, splits=mini_batch)
            query_ids = sampling_method.query(query_budget, z1.to(device))
        elif strategy == "coresetM2" and current_round>warmup:
            device = f"cpu"
            sampling_method = KCenterGreedy(unlabeled_ids, all_ids, splits=mini_batch)
            query_ids = sampling_method.query(query_budget, z2.to(device))
        elif strategy == "coresetMM" and current_round>warmup:
            device = f"cpu"
            sampling_method = KCenterGreedy(unlabeled_ids, all_ids, splits=mini_batch)
            query_ids = sampling_method.query(query_budget, zm.to(device))
        elif strategy == "kmeansMM" and current_round>warmup:
            sampling_method = KMeansSampling(unlabeled_ids)
            query_ids = sampling_method.query(query_budget, query_budget, zm)
        elif strategy == "kmeansM2" and current_round>warmup:
            sampling_method = KMeansSampling(unlabeled_ids)
            query_ids = sampling_method.query(query_budget, query_budget, z2)
        else:
            raise NotImplemented
    return query_ids, config


def query(config, experiment,query_budget, datamodule, strategy_case, strategy_control,
        initial_query_budget,
        current_round, multi_label, logging_path,task_model_logging_path, class_num,
        tb_logger,
        align=False):
    if query_budget %2 !=0:
        query_budget -= 1
        print("new query budget is " + str(query_budget))
    if "warmup" in config.keys():
        warmup=config["warmup"]
    else:
        warmup=0
    unlabeled_ids = np.asarray(datamodule.unlabeled_ids)
    labeled_ids = np.asarray(datamodule.labeled_ids)

    labeled_ids_labels = np.asarray(datamodule.labeled_ids_labels)
    unlabeled_ids_labels = np.asarray(datamodule.unlabeled_ids_labels)

    unlabeled_case_ids = unlabeled_ids[unlabeled_ids_labels==1].tolist()
    labeled_case_ids = labeled_ids[labeled_ids_labels==1].tolist()

    labeled_indice_case = np.where(labeled_ids_labels==1)[0]
    unlabeled_indice_case = np.where(unlabeled_ids_labels==1)[0]

    unlabeled_control_ids = unlabeled_ids[unlabeled_ids_labels==0].tolist()
    labeled_control_ids = labeled_ids[labeled_ids_labels==0].tolist()
    labeled_indice_control = np.where(labeled_ids_labels==0)[0]
    unlabeled_indice_control = np.where(unlabeled_ids_labels==0)[0]

    labeled_label_control = labeled_ids_labels[labeled_indice_control]
    labeled_label_case = labeled_ids_labels[labeled_indice_case]

    all_ids = datamodule.all_ids
    if strategy_control !="all":
        query_budget = query_budget if len(unlabeled_case_ids) >= query_budget//2 else len(unlabeled_case_ids)*2
    else:
        query_budget = query_budget if len(unlabeled_ids) >= query_budget else len(unlabeled_ids)
    print(f"query budget set to {query_budget}, strategy is {strategy_case}, {strategy_control}")
    if query_budget == 0:
        raise ValueError("All unlabeled datas are labeled")
    # query


    query_start_time = time.time()
    if query_budget>1 and strategy_control!="all":
        query_case_ids,config = get_queries(config, experiment,datamodule, strategy_case,
                                            labeled_case_ids,
                                            unlabeled_case_ids,
                                            labeled_indice_case,
                                            unlabeled_indice_case,
                                        query_budget//2,
                                        current_round, multi_label,
                                            initial_query_budget//2,
                                            task_model_logging_path,
                                            class_num,
                                        tb_logger,
                                            labeled_label_control,
                                            warmup=warmup,
                                            align=align,
                                            group="case")
        query_control_ids,config = get_queries(config, experiment,datamodule,strategy_control,
                                               labeled_control_ids,
                                               unlabeled_control_ids,
                                        labeled_indice_control,
                                        unlabeled_indice_control,
                                    query_budget//2,
                                current_round, multi_label,
                                               initial_query_budget//2,
                                               task_model_logging_path,
                                               class_num,
                                                tb_logger,
                                               labeled_label_case,
                                            warmup=warmup,
                                               align=align,
                                               group="control")
        query_ids = query_case_ids + query_control_ids
        nb_cases = len(query_case_ids)
        nb_ctrls = len(query_control_ids)
    else:
        query_ids, config = get_queries(config, experiment,datamodule, strategy_case,
                        labeled_ids.tolist(),
                        unlabeled_ids.tolist(),
                       np.arange(len(labeled_ids)),
                       np.arange(len(unlabeled_ids)),
                       query_budget,
                        current_round, multi_label, initial_query_budget,task_model_logging_path, class_num,
                        tb_logger,labeled_ids_labels,
                                            warmup=warmup,
                        align=align,
                        group="all")
        nb_cases = 0
        nb_ctrls = 0
    query_end_time = time.time()
    # add queried ids to labeled pool
    datamodule.query_for_label(query_ids)

    labeled_ids = datamodule.labeled_ids

    save_label_ids(labeled_ids, path=logging_path)

    return datamodule, query_end_time - query_start_time, query_budget, config, len(query_ids), nb_cases, nb_ctrls



def fit(datamodule, experiment, config, task_model_logging_path,
        each_round_task_model_logging_path, csv_logger, tb_logger):
    """
    Train the model for one round, save checkpoints, and evaluate test metrics.
    Handles callbacks, logging, and checkpointing for each round.
    Returns test metrics dictionary.
    """
    # Print pool sizes for debugging
    print(">>> unlabel pool size>>>", len(datamodule.unlabeled_ids))
    print(">>> labeled pool size>>>", len(datamodule.labeled_ids))

    # Setup callbacks for learning rate monitoring and early stopping
    lr_monitor = LearningRateMonitor(logging_interval='step')
    if "early_stop" in config.keys() and config["early_stop"]:
        early_stop_callback = EarlyStopping(**config["early_stop_params"])
        callbacks = [lr_monitor, early_stop_callback]
    else:
        callbacks = [lr_monitor]

    # Re-initialize model weights for this round
    experiment.model.__init__(config["model_params"])

    # Setup PyTorch Lightning Trainer for fitting
    fitting_trainer = Trainer(
        enable_checkpointing=False,
        default_root_dir=config['save_dir'],
        logger=[csv_logger, tb_logger],
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        **config["trainer_params"]
    )

    # Train model
    fitting_trainer.fit(
        experiment,
        datamodule=datamodule
    )

    # Save main checkpoint for this round
    print(f"saving model to {task_model_logging_path}")
    fitting_trainer.save_checkpoint(
        filepath=task_model_logging_path,
        weights_only=True
    )

    # Optionally save checkpoint for each round
    if config["save_each_round_model"]:
        print(f"saving model to {each_round_task_model_logging_path}")
        fitting_trainer.save_checkpoint(
            filepath=each_round_task_model_logging_path,
            weights_only=True
        )

    # Evaluate test metrics using the saved checkpoint
    test_metrics_dict = fitting_trainer.test(
        experiment,
        datamodule=datamodule,
        ckpt_path=str(task_model_logging_path),
        verbose=False
    )

    return test_metrics_dict

def predict(datamodule, experiment, config, ckpt_path,
                    align=False, save=True):
    # Init model weights
    experiment.model.__init__(config["model_params"])
    experiment.predict_test = True
    trainer = Trainer(
            enable_checkpointing=False,
            default_root_dir=config['save_dir'],
            max_epochs=1,
            devices=[config["trainer_params"]["devices"][0]],
            accelerator="gpu",
            logger=False,
            deterministic=True,
            )
    experiment.predict_test = True
    dataloader = datamodule.test_dataloader(predict=True)
    predict_results = trainer.predict(
            experiment,
            dataloaders = dataloader,
            ckpt_path=str(ckpt_path)
        )
    dataloader = datamodule.test_dataloader(predict=False)
    test_metrics_dict = trainer.test(
        experiment,
            dataloaders = dataloader,
        ckpt_path=str(ckpt_path),
        verbose=False
    )


    if align:
        m1_probs, m2_probs, truem2,  mm_probs, z1, z2, zm, contribution_m1, contribution_m2, \
                delta_m1, delta_m2, delta_m1_logits, delta_m2_logits, labels, sample_id = concat_tensors_from_prediction(predict_results)

        df_z2 = pd.DataFrame(z2)
        df_z2["sample_id"] = sample_id.tolist()
        df_z2["labels"] = labels.tolist()
        df_z2_t = pd.DataFrame(truem2)
        df_z2_t["sample_id"] = sample_id.tolist()
        df_z2_t["labels"] = labels.tolist()
        df_=pd.DataFrame(m1_probs, columns=["m1_p0", "m1_p1"])
        df_[["m2_p0", "m2_p1"]] = m2_probs
        df_["sample_id"] = sample_id.tolist()
        df_["labels"] = labels.tolist()
        if save:
            df_z2.to_csv(os.path.join(config["save_dir"], "z2_pred.csv"), index=None)
            df_z2_t.to_csv(os.path.join(config["save_dir"], "z2_true.csv"), index=None)
            df_.to_csv(os.path.join(config["save_dir"], "pred_prob.csv"), index=None)
    else:
        z1, m1_probs, labels, sample_id = concat_tensors_from_prediction(predict_results)
        df_z2 = None
        df_z2_t = None
        df_ = None
    df_z1 = pd.DataFrame(z1)
    df_z1["sample_id"] = sample_id.tolist()
    df_z1["labels"] = labels.tolist()

    if save:
        df_z1.to_csv(os.path.join(config["save_dir"], "z1_pred.csv"), index=None)
    return test_metrics_dict, df_z1, df_z2, df_z2_t, df_




def test(datamodule, experiment, config,task_model_logging_path,
        each_round_task_model_logging_path, csv_logger, tb_logger):
    # train
    print(">>> unlabel pool size>>>", len(datamodule.unlabeled_ids))
    print(">>> labeled pool size>>>", len(datamodule.labeled_ids))

    # Callbacks
    lr_monitor = LearningRateMonitor(logging_interval='step')
    if "early_stop" in config.keys() and config["early_stop"]:
        early_stop_callback = EarlyStopping(**config["early_stop_params"])
        callbacks = [lr_monitor, early_stop_callback]
    else:
        callbacks = [lr_monitor]

    # Init model weights
    experiment.model.__init__(config["model_params"])

    fitting_trainer = Trainer(
        enable_checkpointing=False,
        default_root_dir=config['save_dir'],
        logger=[csv_logger, tb_logger],
        log_every_n_steps=1,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        **config["trainer_params"]
    )

    test_metrics_dict = fitting_trainer.test(
        experiment,
        datamodule=datamodule,
        ckpt_path=str(each_round_task_model_logging_path),
        verbose=False
    )

    return test_metrics_dict

def define_exp(model_name, model,config,tb_logger=None):

    if model_name == "eomodelalign_cohort":
        experiment = M2ClassificationA_noMM(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align = True
    elif model_name =="eomodelalign_retro":
        experiment = MMClassificationA_noM2(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align = True
    elif model_name =="eomodel_retro":
        experiment = MMClassification_retro(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align = False
    elif "eomodel_omics" in model_name:
        experiment = M2Classification_o(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align=False
    elif "eomodel_cohort" in model_name:
        experiment = M2Classification_noMM(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align=False
    elif "omics_cohort" in model_name:
        experiment = M2Classification_noMM(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align=False
    elif "eomodelalign" in model_name:
        experiment = MMClassificationA(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align = True
    elif model_name == "ehrmodel":
        experiment = UniClassification(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align=False
    else:
        experiment = MMClassification(
            model,
            config,
            config["exp_params"],
            tb_logger
        )
        align=False
    return experiment,align

def save_metrics(metrics_dict, query_time, logging_path,current_round, last_round_logging_path):
    # save all rounds of results into csv
    metrics_names = list(metrics_dict[0].keys()) + ['query_time']
    AL_METRICS[f'round {current_round}'] = list(metrics_dict[0].values()) + [query_time]
    if current_round == 0:
        metrics_dataframe = pd.DataFrame.from_dict(AL_METRICS, orient='index', columns=metrics_names)
    else:
        metrics_dataframe = pd.read_csv(last_round_logging_path / "al_metrics.csv", index_col=0)
        metrics_dataframe = pd.concat(
            [metrics_dataframe, pd.DataFrame.from_dict(AL_METRICS, orient='index', columns=metrics_names)])
    metrics_dataframe.to_csv(logging_path / "al_metrics.csv")
    if current_round != 0:
        os.remove(last_round_logging_path / "al_metrics.csv")


def pretrain_model(config_p, model_dir, fold):
    """
    Pretrain a model for a given fold and save the best encoder and classifier weights.
    Handles logger setup, callbacks, experiment setup, training, and saving results.
    """
    print("Pretraining model in " + model_dir)
    # Ensure save_dir exists
    savedir = os.path.join(model_dir, "save_dir")
    if not os.path.exists(savedir):
        os.mkdir(savedir)
    config_p["save_dir"] = savedir
    seed = config_p["seed"]
    model_name_p = config_p["model_name"]
    dataset_name = config_p["dataset_params"]["dataset_name"]
    # Instantiate model and datamodule
    model_p = MODEL[model_name_p](config_p["model_params"])
    datamodule_p = UniModalDataModule(config_p["dataset_params"])
    current_round_p = 0
    logging_root_dir_p = pathlib.Path(config_p["save_dir"])
    print(logging_root_dir_p)
    logging_path_p = logging_root_dir_p / f"{dataset_name}-{seed}--{fold}" / f"version_{current_round_p}"
    dataset_name_p = config_p["dataset_params"]["dataset_name"]

    # Logger setup
    csv_logger_p = CSVLogger(
        save_dir=str(logging_root_dir_p),
        name=f"{dataset_name_p}-{seed}--{fold}",
        version=current_round_p
    )
    tf_logger_path_p = logging_path_p / "tf"
    if os.path.exists(tf_logger_path_p):
        shutil.rmtree(tf_logger_path_p)
    tb_logger_p = TensorBoardLogger(
        save_dir=str(logging_root_dir_p),
        sub_dir='tf',
        name=f"{dataset_name_p}-{seed}--{fold}",
        version=current_round_p
    )
    # Log hyperparameters
    csv_logger_p.log_hyperparams(config_p)

    # Setup callbacks for monitoring and early stopping
    lr_monitor = LearningRateMonitor(logging_interval='step')
    model_monitor = ModelCheckpoint(
        dirpath=str(logging_root_dir_p),
        filename=f'best_model_{fold}',
        **config_p["model_monitor_params"]
    )

    batch_callback = BatchAccumulatedMetricsCallback(metric_to_function_dict={
        # "accumulated_macro_f1": (f1_score, {'average': 'macro'}),
        "accumulated_macro_ap": (average_precision_score, {'average': 'macro'}),
    })

    if "early_stop" in config_p.keys() and config_p["early_stop"]:
        early_stop_callback = EarlyStopping(**config_p["early_stop_params"])
        callbacks = [model_monitor, lr_monitor, early_stop_callback]  # , batch_callback
    else:
        callbacks = [model_monitor, lr_monitor]  # , batch_callback

    # Experiment setup
    experiment = UniClassification(
        model_p,
        config_p,
        config_p["exp_params"],
        tb_logger_p
    )
    fitting_trainer = Trainer(
        # enable_checkpointing=False,
        default_root_dir=config_p['save_dir'],
        logger=[csv_logger_p, tb_logger_p],
        log_every_n_steps=10,
        num_sanity_val_steps=1,
        callbacks=callbacks,
        **config_p["trainer_params"]
    )

    # Train model
    fitting_trainer.fit(
        experiment,
        datamodule=datamodule_p
    )

    # Print best model checkpoint path and score
    print(model_monitor.best_model_path)
    print(model_monitor.best_model_score)

    # Test best model and save results
    test_metrics_dict = fitting_trainer.test(
        experiment,
        datamodule=datamodule_p,
        ckpt_path=model_monitor.best_model_path,
        verbose=True
    )
    pd.DataFrame(test_metrics_dict).to_csv(os.path.join(model_dir, f"results_{fold}.csv"), index=None)

    # Save pretrained encoder and classifier weights
    torch.save(model_p.m1_model.state_dict(),
               os.path.join(model_dir, f'encoder1_pretrained_{fold}.pth'))
    torch.save(model_p.m1_classifier.state_dict(),
               os.path.join(model_dir, f'classifier1_pretrained_{fold}.pth'))

def initialize(datamodule, experiment, config,task_model_logging_path,
        each_round_task_model_logging_path, csv_logger, tb_logger ):
    # train
    print(">>> unlabel pool size>>>", len(datamodule.unlabeled_ids))
    print(">>> labeled pool size>>>", len(datamodule.labeled_ids))
    # Callbacks
    lr_monitor = LearningRateMonitor(logging_interval='step')
    if "early_stop" in config.keys() and config["early_stop"]:
        early_stop_callback = EarlyStopping(**config["early_stop_params"])
        callbacks = [lr_monitor, early_stop_callback]
    else:
        callbacks = [lr_monitor]

    # Init model weights
    experiment.model.__init__(config["model_params"])

    fitting_trainer = Trainer(
        enable_checkpointing=False,
        default_root_dir=config['save_dir'],
        logger=[csv_logger, tb_logger],
        log_every_n_steps=10,
        num_sanity_val_steps=0,
        callbacks=callbacks,
        **config["trainer_params"]
    )

    fitting_trainer.fit(
        experiment,
        datamodule=datamodule
    )

    print(f"saving model to {task_model_logging_path}")
    fitting_trainer.save_checkpoint(
        filepath=task_model_logging_path,
        weights_only=True
    )

    if config["save_each_round_model"]:
        print(f"saving model to {each_round_task_model_logging_path}")
        fitting_trainer.save_checkpoint(
            filepath=each_round_task_model_logging_path,
            weights_only=True
        )

    test_metrics_dict = fitting_trainer.test(
        experiment,
        datamodule=datamodule,
        ckpt_path=str(task_model_logging_path),
        verbose=False
    )
    test_metrics_dict[0]["Number of samples"] = config["initial_query_budget"]
    test_metrics_dict[0]["query_budget"] = 0
    test_metrics_dict[0]["total query control"] = config["initial_query_budget"]//2
    test_metrics_dict[0]["total query cases"] = config["initial_query_budget"]//2
    test_metrics_dict[0]["fold"] = config["fold"]
    test_metrics_dict[0]["startegy_case"] = config["query_strategy_case"]
    test_metrics_dict[0]["startegy_control"] = config["query_strategy_control"]

    save_metrics(test_metrics_dict, query_time, logging_path, 0, last_round_logging_path)

    return fitting_trainer
