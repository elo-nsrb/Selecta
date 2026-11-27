import argparse

from exp import *
import torch
import pytorch_lightning as pl
import pathlib
from pytorch_lightning import Trainer
from pytorch_lightning.loggers import CSVLogger, TensorBoardLogger
from dataset import *  # Data loading and preprocessing
from model import *    # Model definitions
from pytorch_lightning.callbacks import LearningRateMonitor, EarlyStopping, ModelCheckpoint
from strategy import * # Active learning strategies
import os
import pandas as pd
from collections import OrderedDict
import yaml
import json
from utils import load_config, save_label_ids, concat_tensors_from_prediction
import time
import shutil
import pprint
import torch.nn as nn
from utils.custom_callback import BatchAccumulatedMetricsCallback
from sklearn.metrics import f1_score, average_precision_score
from training_functions import *

# --- Metrics storage ---
AL_METRICS = OrderedDict()


def parse_args():
    """
    Usage: python arrange_by_classes.py <path to downloaded dataset>
    """
    argparser = argparse.ArgumentParser('Run Active Learning on mmimdb dataset')
    argparser.add_argument('-m', '--model_dir', type=str, required=True, help='path to config.yml')
    argparser.add_argument('-d', '--devices', type=str, help='select gpu devices, example --devices 0,1')
    argparser.add_argument('-sctrl', '--strategy_control', type=str, help='select active learning strategy')
    argparser.add_argument('-scase', '--strategy_case', type=str, help='select active learning strategy')
    argparser.add_argument('--seed', type=int, help='choose global seed for pytorch, numpy and random')
    argparser.add_argument('--start_fold', type=int, default=0, help='choose global seed for pytorch, numpy and random')
    argparser.add_argument('--end_fold', type=int, default=0, help='choose global seed for pytorch, numpy and random')
    argparser.add_argument('--start_round', default=0, type=int, required=True, help='current round number')
    argparser.add_argument('--end_round', default=0, type=int, required=True, help='current round number')
    argparser.add_argument('--dataset_dir', type=str, help='path to dataset directory')
    argparser.add_argument('--test', action="store_true", help='test model')
    argparser.add_argument('--predict', action="store_true", help='Predict model')
    argparser.add_argument('--ckpt_pth', default="", help='Predict from model')
    argparser.add_argument('--force_save_each_round', action="store_true",
                          help='save every round\'s checkpoint regardless of fold '
                              '(normally only fold 0 does); needed to get a budget-matched '
                              'checkpoint for folds > 0, e.g. for a fair cross-fold comparison '
                              'at a fixed cohort size via --end_round')
    args = argparser.parse_args()

    # load pre-set config file
    if args.predict:
        config = load_config(os.path.join(args.model_dir, "hparams.yaml"))
    else:
        config = load_config(os.path.join(args.model_dir, "config.yml"))
    config["model_dir"] = args.model_dir

    # Ensure save_dir exists
    savedir = os.path.join(config["model_dir"],"save_dir")
    if not os.path.exists(savedir):
        os.mkdir(savedir)
    config["save_dir"] = savedir

    # update config according to args
    if args.devices:
        config["trainer_params"]["devices"] = [int(d) for d in args.devices.split(',')]
    if args.strategy_control:
        config["query_strategy_control"] = args.strategy_control
    if args.strategy_case:
        config["query_strategy_case"] = args.strategy_case
    if args.seed:
        config['manual_seed'] = args.seed
    if args.dataset_dir:
        config['dataset_params']['root_dir'] = args.dataset_dir
    if "embedding_file" in config["model_params"].keys():
        config["model_params"]["embedding_file"] = \
            os.path.join(config["dataset_params"]["root_dir"], config["model_params"]["embedding_file"])

    # Set initial query budget if not present
    if "initial_query_budget" not in config.keys():
        if "query_budget" not in config.keys():
            config["initial_query_budget"] = 0
        else:
            config["initial_query_budget"] = config["query_budget"]

    config["test"] = args.test
    config["predict"] = args.predict
    config["restore_ckpt"] = args.ckpt_pth
    config["start_round"] = args.start_round
    config["end_round"] = args.end_round
    config["start_fold"] = args.start_fold
    config["end_fold"] = args.end_fold
    config["force_save_each_round"] = args.force_save_each_round

    return config





if __name__ == "__main__":
    # --- Set deterministic options for reproducibility ---
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.use_deterministic_algorithms(True)

    # --- Parse command-line arguments and load config ---
    config = parse_args()
    savedir = os.path.join(config["model_dir"],"save_dir")
    if not os.path.exists(savedir):
        os.mkdir(savedir)
    config["save_dir"] = savedir

    # Print config for debugging
    pprint.pprint(config, indent=4)

    # --- Extract key parameters from config ---
    model_name = config["model_name"]
    if model_name != "ehrmodel":
        strategy_control = config["query_strategy_control"]
        strategy_case = config["query_strategy_case"]
        query_budget = config['query_budget']
        initial_query_budget = config['initial_query_budget']
        m2_name = config["m2"]
    else:
        strategy_control =""
        strategy_case =""
    seed = config['manual_seed']
    dataset_name = config['dataset_params']["dataset_name"]
    multi_label = bool(config["multi_label"])
    class_num = config["model_params"]["n_classes"]
    logging_root_dir = pathlib.Path(config["save_dir"])
    save_each_round_model = config["save_each_round_model"]
    m1_name = config["m1"]
    # Raw (non-MOTOR) diagnosis runs have no compatible pretrained EHR
    # checkpoint - raw counts have a different feature space/dimensionality
    # than the MOTOR embeddings the pretrained checkpoints were trained on,
    # and m1_w is 0 for these configs anyway - so skip pretraining/loading
    # for them and leave the EHR encoder/classifier at their fresh random init.
    is_raw_diagnosis = (model_name == "omics_cohort" and dataset_name == "ehrproteomics_raw")

    # --- Seed everything for reproducibility ---
    pl.seed_everything(seed, workers=True)

    # --- Main experiment loop over folds ---
    for fold in range(config["start_fold"], config["end_fold"]):
        # Set fold in config and toggle model saving
        config['dataset_params']["fold"] = fold
        if fold == 0 or config.get("force_save_each_round"):
            config["save_each_round_model"] = True
        else:
            config["save_each_round_model"] = False

        # --- Model setup ---
        if is_raw_diagnosis:
            # Raw EHR feature selection is fit per-fold (each fold's train
            # split is a different subset of patients, so a different
            # feature count survives the prevalence filter) - size the
            # model to match this fold specifically rather than reusing a
            # single static input_size across every fold.
            input_size_by_fold = config["model_params"]["ehr_model"].get("input_size_by_fold")
            if not input_size_by_fold or fold not in input_size_by_fold:
                raise ValueError(
                    f"model_params.ehr_model.input_size_by_fold has no entry for fold {fold} - "
                    f"run src/preprocessing/compute_raw_input_sizes_per_fold.py --folds {fold} first"
                )
            fold_input_size = input_size_by_fold[fold]
            config["model_params"]["ehr_model"]["input_size"] = fold_input_size
            config["model_params"]["ehr_model"]["output_size"] = fold_input_size
        model = MODEL[model_name](config["model_params"])
        # Pretrain encoder if needed
        if model_name != "ehrmodel" and not is_raw_diagnosis:
            pretrained_path_enc = os.path.join(config["pretrained_model_dir"], f'encoder1_pretrained_{fold}.pth')
            if not os.path.exists(pretrained_path_enc):
                config_pretrain = config["pretrained_model_dir"]
                config_p = load_config(os.path.join(config_pretrain, "config.yml"))
                config_p['dataset_params']["fold"] = fold
                config_p["model_dir"] = config_pretrain
                config_p["dataset_params"]["fold"] = fold
                pretrain_model(config_p, config_pretrain, fold)

        # Path for saving model checkpoints
        task_model_logging_path = logging_root_dir / f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}" / "task_model.ckpt"

        # --- Data module setup ---
        datamodule = MultiModalDataModule(config["dataset_params"])

        # --- Main experiment loop over rounds ---
        for current_round in range(config["start_round"], config["end_round"]):
            current_round = int(current_round)
            config["current_round"] = current_round
            logging_path = logging_root_dir / f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}" / f"version_{current_round}"
            last_round_logging_path = logging_root_dir / f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}" / f"version_{current_round - 1}"
            each_round_task_model_logging_path = logging_path / "checkpoints" / "task_model.ckpt"

            # --- Only proceed if first round or previous round labels exist ---
            if int(current_round) == 0 or os.path.exists(last_round_logging_path / "label.txt"):
                # Load previously labeled IDs
                previous_labeled_ids = load_previous_labeled_ids(current_round, last_round_logging_path)
                print(current_round)
                if int(current_round) != 0:
                    print(len(previous_labeled_ids))
                    print(current_round)
                    assert len(previous_labeled_ids) == query_budget * (
                        current_round - 1) + initial_query_budget, "Error when loading labeled ids"
                # Add previous labeled IDs to datapool
                datamodule.train_dataset.query_for_label(previous_labeled_ids)
                unlabeled_ids_labels = np.asarray(datamodule.unlabeled_ids_labels)

                # Find case IDs among unlabeled
                unlabeled_case_ids = unlabeled_ids_labels[unlabeled_ids_labels == 1].tolist()
                print(len(unlabeled_case_ids))

                # --- Active learning query logic ---
                # Unconditional (vs. runner_loop.py's gate): this variant is specifically
                # for unlimited-budget ("all_motor" full-cohort ceiling) runs, where
                # query_budget (e.g. 20000000) is deliberately far larger than any real
                # disease's case pool, so the original gate (len(unlabeled_case_ids) >=
                # query_budget) never passes and silently skips every round. Matches the
                # postdoctoral runner_loop_2.py this is based on, which is what actually
                # produced the existing all_motor ceiling results for the other diseases.
                if True:
                    # Handle delta lists for dcom strategies in first two rounds
                    if current_round < 2:
                        if "dcom" in strategy_control:
                            config["al_params"]["control"]["delta_lst"] = [config["al_params"]["control"]["initial_delta"]] * query_budget
                            config["al_params"]["control"]["delta_avg_lst"] = [config["al_params"]["control"]["initial_delta"]]
                            config["al_params"]["control"]["delta_std_lst"] = []
                        if "dcom" in strategy_case:
                            config["al_params"]["case"]["delta_lst"] = [config["al_params"]["case"]["initial_delta"]] * query_budget
                            config["al_params"]["case"]["delta_avg_lst"] = [config["al_params"]["case"]["initial_delta"]]
                            config["al_params"]["case"]["delta_std_lst"] = []
                    else:
                        # Load previous round's config for dcom strategies
                        with open(os.path.join(str(last_round_logging_path), "config.json"), "r") as f:
                            past_conf = json.load(f)
                        if "dcom" in strategy_control:
                            config["al_params"]["control"]["delta_lst"] = past_conf["al_params"]["control"]["delta_lst"]
                            config["al_params"]["control"]["delta_avg_lst"] = past_conf["al_params"]["control"]["delta_avg_lst"]
                            config["al_params"]["control"]["delta_std_lst"] = past_conf["al_params"]["control"]["delta_std_lst"]
                            delta_lst_float = [np.float32(delta) for delta in config["al_params"]["control"]["delta_lst"]]
                            next_initial_deltas = [str(round(np.average(delta_lst_float), 2))] * query_budget
                            config["al_params"]["control"]["delta_lst"].extend(next_initial_deltas)
                            print("Current Control delta list: ", config["al_params"]["control"]["delta_lst"])
                            print("Current Control delta avg list: ", config["al_params"]["control"]["delta_avg_lst"])
                            print("Current Control delta std list: ", config["al_params"]["control"]["delta_std_lst"])
                        if "dcom" in strategy_case:
                            config["al_params"]["case"]["delta_lst"] = past_conf["al_params"]["case"]["delta_lst"]
                            config["al_params"]["case"]["delta_avg_lst"] = past_conf["al_params"]["case"]["delta_avg_lst"]
                            config["al_params"]["case"]["delta_std_lst"] = past_conf["al_params"]["case"]["delta_std_lst"]
                            delta_lst_float = [np.float32(delta) for delta in config["al_params"]["case"]["delta_lst"]]
                            next_initial_deltas = [str(round(np.average(delta_lst_float), 2))] * query_budget
                            config["al_params"]["case"]["delta_lst"].extend(next_initial_deltas)
                            print("Current Case delta list: ", config["al_params"]["case"]["delta_lst"])
                            print("Current Case delta avg list: ", config["al_params"]["case"]["delta_avg_lst"])
                            print("Current Case delta std list: ", config["al_params"]["case"]["delta_std_lst"])
                        # Convert query_budget to int if needed
                        if isinstance(query_budget, float):
                            query_budget = int(query_budget * len(datamodule.train_dataset.all_ids))
                        elif isinstance(query_budget, int):
                            query_budget = int(query_budget)
                        else:
                            raise "please check query budget"

                    # --- Logger setup ---
                    tf_logger_path = logging_path / "tf"
                    if os.path.exists(tf_logger_path):
                        if not config["test"]:
                            shutil.rmtree(tf_logger_path)
                    print("CSV Logger")
                    csv_logger = CSVLogger(
                        save_dir=str(logging_root_dir),
                        name=f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}",
                        version=current_round
                    )
                    tb_logger = TensorBoardLogger(
                        save_dir=str(logging_root_dir),
                        sub_dir='tf',
                        name=f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}",
                        version=current_round
                    )
                    csv_logger.log_hyperparams(config)

                    # --- Experiment setup and training ---
                    experiment, align = define_exp(model_name, model, config, tb_logger)
                    # Load pretrained weights if needed
                    if model_name != "ehrmodel" and not is_raw_diagnosis:
                        checkpoint = torch.load(config["pretrained_model_dir"] + f"/save_dir/best_model_{fold}.ckpt", weights_only=False)
                        experiment.model.load_state_dict(checkpoint, strict=False)

                    # Query for new samples and train
                    (datamodule, query_time, query_budget, config, len_query, nb_cases, nb_ctrls) = query(
                        config, experiment, query_budget, datamodule, strategy_case, strategy_control,
                        initial_query_budget, current_round, multi_label, logging_path, task_model_logging_path,
                        class_num, tb_logger, align=align)

                    # Fit model and collect metrics
                    metrics_dict = fit(
                        datamodule, experiment, config, task_model_logging_path, each_round_task_model_logging_path,
                        csv_logger, tb_logger)
                    metrics_dict[0]["Number of samples"] = current_round * query_budget + config["initial_query_budget"]
                    metrics_dict[0]["query_budget"] = query_budget
                    metrics_dict[0]["total_query_budget"] = len_query
                    metrics_dict[0]["total query control"] = nb_ctrls
                    metrics_dict[0]["total query cases"] = nb_cases
                    metrics_dict[0]["fold"] = fold
                    metrics_dict[0]["startegy_case"] = config["query_strategy_case"]
                    metrics_dict[0]["startegy_control"] = config["query_strategy_control"]

                    # Save metrics and config for this round
                    save_metrics(metrics_dict, query_time, logging_path, current_round, last_round_logging_path)
                    with open(os.path.join(str(logging_path), "config.json"), "w") as f:
                        json.dump(config, f)
                    print("Done")
