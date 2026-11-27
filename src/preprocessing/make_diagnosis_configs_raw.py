"""
Generate raw-EHR-count variants of the diagnosis configs under
experiments/diagnosis/, for the "raw features vs MOTOR" ablation arm.

For each experiments/diagnosis/<disease>/config.yml (the MOTOR arm), writes
experiments/diagnosis_raw/<disease>/config.yml with:
  - dataset_params.dataset_name -> "ehrproteomics_raw"
  - dataset_params.ehr_csv -> the shared raw_features.parquet
  - dataset_params.root_dir -> a *disease-specific* cache dir. Raw feature
    selection (src/dataset/ehromics_raw.py) is fit per-disease on that
    disease's train split, so diseases must NOT share a root_dir the way
    the MOTOR configs do - otherwise one disease's selected-feature list
    would silently leak into another's.
  - model_params.ehr_model.input_size_by_fold -> left empty. Raw feature
    selection is fit per-fold (each fold's train split is a different
    patient subset, so a different feature count survives the prevalence
    filter), so a single static input_size can't serve every fold. Run
    src/preprocessing/compute_raw_input_sizes_per_fold.py on the generated
    config to populate this per-fold; src/runner_loop.py reads it and
    resizes model_params.ehr_model.input_size/output_size to match each
    fold before constructing the model.

Usage:
    python make_diagnosis_configs_raw.py \
        --motor_root experiments/diagnosis \
        --output_root experiments/diagnosis_raw \
        --raw_features_parquet data/raw_features.parquet \
        --raw_cache_root data/raw_cache
"""
import argparse
import copy
import pathlib

import yaml

INPUT_SIZE_PLACEHOLDER = "TODO_SET_AFTER_FIRST_RUN"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--motor_root", default="experiments/diagnosis",
                         help="Root dir with one <disease>/config.yml per disease (the MOTOR arm)")
    parser.add_argument("--output_root", default="experiments/diagnosis_raw",
                         help="Where to write <output_root>/<disease>/config.yml")
    parser.add_argument("--raw_features_parquet", default="data/raw_features.parquet",
                         help="Path to the raw OMOP-count feature parquet "
                              "(output of build_raw_omop_counts.py), shared across diseases")
    parser.add_argument("--raw_cache_root", default="data/raw_cache",
                         help="Root dir for per-disease dataset caches; "
                              "each disease gets raw_cache_root/<disease>/")
    args = parser.parse_args()

    motor_root = pathlib.Path(args.motor_root)
    output_root = pathlib.Path(args.output_root)
    raw_features_parquet = str(pathlib.Path(args.raw_features_parquet).resolve())
    raw_cache_root = pathlib.Path(args.raw_cache_root).resolve()

    for disease_dir in sorted(p for p in motor_root.iterdir() if p.is_dir()):
        config_path = disease_dir / "config.yml"
        if not config_path.is_file():
            continue
        disease = disease_dir.name

        with open(config_path) as f:
            cfg = yaml.safe_load(f)
        cfg = copy.deepcopy(cfg)

        disease_cache_dir = raw_cache_root / disease
        disease_cache_dir.mkdir(parents=True, exist_ok=True)

        cfg["dataset_params"]["dataset_name"] = "ehrproteomics_raw"
        cfg["dataset_params"]["ehr_csv"] = raw_features_parquet
        cfg["dataset_params"]["root_dir"] = str(disease_cache_dir) + "/"
        cfg["model_params"]["ehr_model"]["input_size"] = INPUT_SIZE_PLACEHOLDER
        cfg["model_params"]["ehr_model"]["output_size"] = INPUT_SIZE_PLACEHOLDER
        cfg["model_params"]["ehr_model"]["input_size_by_fold"] = {}

        out_dir = output_root / disease
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "config.yml"
        with open(out_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"Wrote {out_path}  (root_dir={disease_cache_dir}/, "
              f"input_size left as {INPUT_SIZE_PLACEHOLDER!r})")


if __name__ == "__main__":
    main()
