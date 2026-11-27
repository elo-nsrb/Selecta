"""
Generate per-diagnosis experiment config.yml files from the shared template
(experiments/diagnosis/config.yml), so src/job_runner_loop_diagnosis.sh can
run the SELECTA / random / kmeans ablation across every diagnosis task.

Only `task_cols` and `pretrained_model_dir` differ per diagnosis - every
other field (dataset paths, model architecture, training params) is shared,
since all diagnoses are predicted from the same task_csv / EHR+omics files.

IMPORTANT: `task_cols` below is a best-effort guess from the experiment
folder name; verify it matches the exact column name in your task_csv
before running - this script does not open task_csv to check.

Usage:
    python make_diagnosis_configs.py \
        --pretrained_root /path/to/cohort_design_ok \
        --output_root experiments/diagnosis
"""
import argparse
import copy
import pathlib

import yaml

# disease_key (matches "test_<disease_key>" pretrained-dir naming) -> task_cols guess.
# VERIFY each value against the exact column name in your task_csv.
DISEASES = {
    "all_dementia": "All dementia",
    "all_heart_disease": "All ischemic heart disease",
    "cancer": "Cancer",
    "cerebrovascular_disease": "Cerebrovascular disease",
    "chronic_kidney_disease": "Chronic kidney disease",
    "COPD": "COPD",
    "depressive_episode": "Depressive episode",
    "diabetes": "Diabetes",
    "osteoarthritis": "Osteoarthritis",
    "osteoporosis": "Osteoporosis",
    "rheumatoid_arthritis": "Rheumatoid arthritis",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--template_config", default="experiments/diagnosis/config.yml",
                         help="Existing config.yml to use as the shared template")
    parser.add_argument("--pretrained_root", required=True,
                         help="Root dir containing one 'test_<disease>/pretrained_ehr_classifier_only' "
                              "folder per diagnosis (e.g. .../cohort_design_ok)")
    parser.add_argument("--output_root", default="experiments/diagnosis",
                         help="Where to write <output_root>/<disease>/config.yml")
    args = parser.parse_args()

    with open(args.template_config) as f:
        template = yaml.safe_load(f)

    pretrained_root = pathlib.Path(args.pretrained_root)
    output_root = pathlib.Path(args.output_root)

    for disease_key, task_cols in DISEASES.items():
        cfg = copy.deepcopy(template)
        cfg["dataset_params"]["task_cols"] = task_cols
        cfg["pretrained_model_dir"] = str(
            pretrained_root / f"test_{disease_key}" / "pretrained_ehr_classifier_only"
        ) + "/"

        out_dir = output_root / disease_key
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "config.yml"
        with open(out_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"Wrote {out_path}  (task_cols={task_cols!r})")


if __name__ == "__main__":
    main()
