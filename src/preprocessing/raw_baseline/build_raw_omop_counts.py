"""
Build a raw (non-learned) EHR feature matrix from OMOP CDM tables, counting
domain events per patient up to each patient's prediction time.

This is the "raw features" baseline against the MOTOR-embedding arm in the
feature-representation ablation: same person_id + N-feature-column schema
that src/dataset/ehromics.py expects for `ehr_csv`, just with raw event
counts instead of a learned embedding.

Builds one feature matrix for the *whole* cohort (all person_ids in
prediction_times_csv), matching how the MOTOR embeddings are produced once
and shared across folds. Per-fold train/val/test splitting happens
downstream, at load time, via `split_csv` in src/dataset/ehromics.py /
src/dataset/ehr.py (get_split()) - this script does not know about folds.

Usage:
    python build_raw_omop_counts.py \
        --omop_dir /path/to/omop_cdm_tables \
        --prediction_times_csv /path/to/prediction_times.csv \
        --top_k 2000 \
        --output_parquet /path/to/raw_features.parquet

prediction_times_csv needs an ID column and a time column; if they aren't
literally named "person_id" / "prediction_time" (e.g. cohort files often use
"patient_id"), pass --person_col / --time_col to tell the script what to
rename from.
"""
import argparse
import pathlib

import pandas as pd

# Standard OMOP CDM domain tables and their concept/date columns.
# Add entries here if you need other domains (e.g. "visit_occurrence").
DEFAULT_DOMAINS = {
    "condition_occurrence": {"concept_col": "condition_concept_id", "date_col": "condition_start_date"},
    "drug_exposure": {"concept_col": "drug_concept_id", "date_col": "drug_exposure_start_date"},
    "procedure_occurrence": {"concept_col": "procedure_concept_id", "date_col": "procedure_date"},
    "measurement": {"concept_col": "measurement_concept_id", "date_col": "measurement_date"},
    "observation": {"concept_col": "observation_concept_id", "date_col": "observation_date"},
}


def load_prediction_times(path, person_col="person_id", time_col="prediction_time"):
    df = pd.read_csv(path, parse_dates=[time_col])
    df = df.rename(columns={person_col: "person_id", time_col: "prediction_time"})
    return df[["person_id", "prediction_time"]].drop_duplicates("person_id")


def read_omop_table(omop_dir, table_name):
    root = pathlib.Path(omop_dir)
    csv_path = root / f"{table_name}.csv"
    parquet_path = root / f"{table_name}.parquet"
    parquet_dir = root / table_name
    if parquet_path.exists():
        return pd.read_parquet(parquet_path)
    if parquet_dir.is_dir():
        return pd.read_parquet(parquet_dir)
    if csv_path.exists():
        return pd.read_csv(csv_path)
    raise FileNotFoundError(
        f"Could not find OMOP table '{table_name}' under {omop_dir} "
        f"(looked for {csv_path}, {parquet_path}, {parquet_dir}/)"
    )


def count_domain_events(events, concept_col, date_col, prediction_times, prefix):
    events = events[["person_id", concept_col, date_col]].dropna(subset=[concept_col])
    events = events.merge(prediction_times, on="person_id", how="inner")
    events[date_col] = pd.to_datetime(events[date_col], errors="coerce")
    # Strict "<" avoids leaking same-day-as-prediction events into the features.
    events = events[events[date_col] < events["prediction_time"]]

    counts = events.groupby(["person_id", concept_col]).size().reset_index(name="count")
    wide = counts.pivot(index="person_id", columns=concept_col, values="count")
    wide.columns = [f"{prefix}_{int(c)}" for c in wide.columns]
    return wide


def prune_vocabulary(wide, top_k, min_patients):
    prevalence = (wide > 0).sum(axis=0)

    keep = prevalence[prevalence >= min_patients].index
    if top_k is not None:
        keep = prevalence.loc[keep].sort_values(ascending=False).head(top_k).index
    return wide[keep]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--omop_dir", required=True, help="Root directory containing OMOP CDM tables")
    parser.add_argument("--prediction_times_csv", required=True,
                         help="CSV with an ID column and a prediction-time column")
    parser.add_argument("--person_col", default="person_id",
                         help="Name of the patient-ID column in prediction_times_csv "
                              "(e.g. 'patient_id' if that's what your cohort file uses)")
    parser.add_argument("--time_col", default="prediction_time",
                         help="Name of the prediction-time column in prediction_times_csv")
    parser.add_argument("--domains", nargs="+", default=list(DEFAULT_DOMAINS.keys()),
                         help="OMOP domain tables to aggregate")
    parser.add_argument("--top_k", type=int, default=None,
                         help="Keep only the top_k most prevalent concepts per domain")
    parser.add_argument("--min_patients", type=int, default=5,
                         help="Drop concepts observed in fewer than this many patients")
    parser.add_argument("--output_parquet", required=True)
    args = parser.parse_args()

    prediction_times = load_prediction_times(args.prediction_times_csv,
                                              person_col=args.person_col,
                                              time_col=args.time_col)

    domain_frames = []
    for domain in args.domains:
        if domain not in DEFAULT_DOMAINS:
            raise ValueError(
                f"Unknown domain '{domain}' - add it to DEFAULT_DOMAINS with its "
                f"concept/date column names"
            )
        cfg = DEFAULT_DOMAINS[domain]
        events = read_omop_table(args.omop_dir, domain)
        wide = count_domain_events(events, cfg["concept_col"], cfg["date_col"],
                                    prediction_times, prefix=domain)
        wide = prune_vocabulary(wide, top_k=args.top_k, min_patients=args.min_patients)
        domain_frames.append(wide)
        print(f"{domain}: {wide.shape[1]} concept features, {wide.shape[0]} patients with >=1 event")

    features = pd.concat(domain_frames, axis=1)
    features = features.reindex(prediction_times["person_id"].unique()).fillna(0.0)
    features.index.name = "person_id"
    features = features.reset_index()

    features.to_parquet(args.output_parquet, index=False)
    print(f"Wrote raw feature matrix: {features.shape[0]} patients x "
          f"{features.shape[1] - 1} features -> {args.output_parquet}")


if __name__ == "__main__":
    main()
