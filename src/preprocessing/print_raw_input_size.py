"""
Print the number of EHR features src/dataset/ehromics_raw.py::EhrProteomicsRaw
would keep for a given diagnosis config, after its per-disease train-split
prevalence filter - so you can fill in model_params.ehr_model.input_size in
that config before running training.

This only instantiates the train-split dataset object (loads/caches the raw
feature parquet and fits the prevalence filter); it does not build the model
or run any training.

Usage:
    python print_raw_input_size.py --config experiments/diagnosis_raw/COPD/config.yml
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # add src/ to path

import yaml

from dataset.ehromics_raw import EhrProteomicsRaw


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a diagnosis_raw config.yml")
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)

    dataset_cfg = dict(config["dataset_params"])
    dataset_cfg.setdefault("fold", 0)

    dataset = EhrProteomicsRaw(mode="train", dataset_cfg=dataset_cfg)
    n_features = len(dataset.ehr.columns) - 1  # exclude the person_id column
    print(f"input_size for {args.config}: {n_features}")


if __name__ == "__main__":
    main()
