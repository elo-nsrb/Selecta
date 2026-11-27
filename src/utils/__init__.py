import yaml
import argparse
import os
import torch
import pandas as pd

def filter_dataframe(df, criteria):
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

def concat_tensors_from_prediction(predict_epoch_outputs):
    item_numbers = len(predict_epoch_outputs[0])
    concat_tensors = []
    for i in range(item_numbers):

        concat_tensor = [each_batch[i] for each_batch in predict_epoch_outputs]
        if concat_tensor[0] is None:
            concat_tensor = None
        else:
            if concat_tensor[0].dim() == 3:
                # size [mc_itration, num_data, feature_dim]
                concat_tensor = torch.cat(concat_tensor, dim=1)
            elif concat_tensor[0].dim() == 2:
                # size [num_data, feature_dim]
                concat_tensor = torch.cat(concat_tensor, dim=0)
            elif concat_tensor[0].dim() == 1:
                # size [num_data]
                concat_tensor = torch.cat(concat_tensor, dim=0)
            else:
                raise "don't support more than 3 dim"

        concat_tensors.append(concat_tensor)
    return concat_tensors


def load_config(config_file_path):
    # load config file
    with open(config_file_path, 'r') as file:
        try:
            config = yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(exc)

    return config


def parse_args(config):
    """
    Usage: python arrange_by_classes.py <path to downloaded dataset>
    """
    argparser = argparse.ArgumentParser('Run Active Learning on mmimdb dataset')
    argparser.add_argument('-d', '--devices', type=str, help='select gpu devices, example --devices 0,1')
    argparser.add_argument('-s', '--strategy', type=str, help='select active learning strategy')
    argparser.add_argument('--seed', type=int, help='choose global seed for pytorch, numpy and random')
    argparser.add_argument('-r', '--round', type=int, required=True, help='current round number')
    args = argparser.parse_args()
    if args.devices:
        print(config["trainer_params"]["devices"])
        config["trainer_params"]["devices"] = [int(d) for d in args.devices.split(',')]
        print(config["trainer_params"]["devices"])
    if args.strategy:
        config["query_strategy"] = args.strategy
    if args.seed:
        config["logging_params"]["manual_seed"] = args.seed
    config["current_round"] = args.round
    return config


def save_label_ids(label_ids, path):
    ids = label_ids.copy()
    ids.sort()
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "label.txt"), "w") as file:
        for id in ids:
            file.write(str(id) + "\n")

def config_logger(current_round, config, logging_root_dir, fold):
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
    logging_path = logging_root_dir / f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}" / f"version_{current_round}"
    last_round_logging_path = logging_root_dir / f"{dataset_name}-{strategy_case}-{strategy_control}-{fold}-{seed}" / f"version_{current_round - 1}"
    each_round_task_model_logging_path = logging_path / "checkpoints" / "task_model.ckpt"
    # Loggers setup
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
    return tf_logger, csv_logger , logging_path, each_round_task_model_logging_path
