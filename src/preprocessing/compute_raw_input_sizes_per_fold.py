"""
Compute per-fold EHR feature selections (and resulting input_size) for a
raw-diagnosis config, in a single pass over raw_features.parquet covering
every requested fold at once - rather than one full file scan per fold.

Each fold's train split is a different subset of patients (per
split_csv), so src/dataset/ehromics_raw.py::EhrProteomicsRaw fits its
0.1%-prevalence feature filter independently per fold, and the resulting
feature count genuinely differs by fold. Scanning the file once per fold
would be correct but is expensive (each full scan already took tens of
minutes in testing); this script buckets every scanned row into whichever
fold(s) it belongs to and accumulates per-fold prevalence stats together,
so N folds only cost one scan instead of N.

Writes the same cache files EhrProteomicsRaw.select_ehr_features() expects
(root_dir/raw_ehr_selected_cols_fold{N}.pkl), so the real training run
just loads them instead of recomputing. Also prints each fold's input_size
so it can be filled into model_params.ehr_model.input_size_by_fold.

Usage:
    python compute_raw_input_sizes_per_fold.py \
        --config experiments/diagnosis_raw/COPD/config.yml \
        --folds 1 2 3 4
"""
import argparse
import pathlib
import pickle
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))  # add src/ to path

import pandas as pd
import pyarrow.parquet as pq
import yaml


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True, help="Path to a diagnosis_raw config.yml")
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4],
                         help="Which folds to compute (default: 0-4)")
    parser.add_argument("--batch_size", type=int, default=5000)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    dataset_cfg = config["dataset_params"]
    person_id = dataset_cfg["person_id"]
    min_prevalence = dataset_cfg.get("ehr_min_prevalence", 0.001)
    root_dir = pathlib.Path(dataset_cfg["root_dir"])
    root_dir.mkdir(parents=True, exist_ok=True)

    split_csv = pd.read_csv(dataset_cfg["split_csv"])

    train_ids_by_fold = {}
    for fold in args.folds:
        fold_col = f"fold{fold}"
        split_ = split_csv[[person_id, fold_col]]
        train_ids_by_fold[fold] = set(split_[split_[fold_col] == "train"][person_id].unique().tolist())

    pf = pq.ParquetFile(dataset_cfg["ehr_csv"])
    nonzero_counts = {fold: None for fold in args.folds}
    totals = {fold: 0 for fold in args.folds}
    n_seen = 0

    for batch in pf.iter_batches(batch_size=args.batch_size):
        df_batch = batch.to_pandas()
        n_seen += len(df_batch)
        feature_cols = [c for c in df_batch.columns if c != person_id]
        for fold in args.folds:
            mask = df_batch[person_id].isin(train_ids_by_fold[fold])
            if mask.any():
                counts = (df_batch.loc[mask, feature_cols] > 0).sum(axis=0)
                nonzero_counts[fold] = counts if nonzero_counts[fold] is None else nonzero_counts[fold] + counts
                totals[fold] += int(mask.sum())
        print(f"scanned {n_seen} rows", end="\r")
    print()

    for fold in args.folds:
        prevalence = nonzero_counts[fold] / totals[fold]
        selected = prevalence[prevalence >= min_prevalence].index.tolist()
        cols_path = root_dir / f"raw_ehr_selected_cols_fold{fold}.pkl"
        with open(cols_path, "wb") as f:
            pickle.dump(selected, f)
        print(f"fold {fold}: {totals[fold]} train patients, "
              f"input_size={len(selected)} (prevalence >= {min_prevalence:.1%}) -> {cols_path}")


if __name__ == "__main__":
    main()
