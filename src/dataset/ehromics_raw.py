"""
EhrProteomicsRaw: raw (non-learned) EHR feature variant of EhrProteomics.

Raw OMOP-derived event counts (src/preprocessing/raw_baseline/build_raw_omop_counts.py)
are extremely sparse and high-dimensional - one column per concept_id - so
most columns are near-all-zero for any given diagnosis cohort. This keeps
only EHR columns present in more than `ehr_min_prevalence` fraction of the
*train*-fold patients (fit on train, reused for val/test, per fold/task
via dataset_cfg), so the raw arm isn't handicapped by thousands of
all-zero columns relative to the dense MOTOR-embedding arm.
"""
import os
import pickle

import pandas as pd
import pyarrow.parquet as pq

from .ehromics import EhrProteomics


class EhrProteomicsRaw(EhrProteomics):
    def read_ehr_table(self, state_id, batch_size=5000):
        """
        raw_features.parquet covers the whole cohort (hundreds of thousands
        of patients x tens of thousands of concept columns), unsorted by
        person_id - so pyarrow's read_table(filters=...) can't skip row
        groups and still decodes the entire file before filtering. Instead,
        stream through it in small row batches, keeping only the rows for
        this fold/mode's patients and discarding the rest immediately, so
        peak memory is bounded by one batch rather than the whole table.
        """
        state_id_set = set(state_id)
        pf = pq.ParquetFile(self.dataset_cfg["ehr_csv"])
        matched = []
        n_seen = 0
        for batch in pf.iter_batches(batch_size=batch_size):
            df_batch = batch.to_pandas()
            n_seen += len(df_batch)
            mask = df_batch[self.person_id].isin(state_id_set)
            if mask.any():
                matched.append(df_batch[mask])
            print(f"[EhrProteomicsRaw] scanned {n_seen} rows, "
                  f"matched {sum(len(m) for m in matched)} so far", end="\r")
        print()
        if not matched:
            return pf.schema_arrow.empty_table().to_pandas()
        return pd.concat(matched, ignore_index=True)

    def select_ehr_features(self):
        min_prevalence = self.dataset_cfg.get("ehr_min_prevalence", 0.001)
        # Prevalence is fit on that fold's train split, which differs per
        # fold - the selected-columns file must be fold-specific too, or
        # different folds would silently overwrite each other's selection.
        cols_path = os.path.join(self.dataset_root_dir, f"raw_ehr_selected_cols_fold{self.fold}.pkl")

        if self.mode == "train":
            feature_cols = [c for c in self.ehr.columns if c != self.person_id]
            prevalence = (self.ehr[feature_cols] > 0).mean(axis=0)
            selected = prevalence[prevalence >= min_prevalence].index.tolist()
            with open(cols_path, "wb") as f:
                pickle.dump(selected, f)
        else:
            if not os.path.exists(cols_path):
                raise FileNotFoundError(
                    f"{cols_path} not found - instantiate the train split of this "
                    f"dataset first so feature selection can be fit and saved"
                )
            with open(cols_path, "rb") as f:
                selected = pickle.load(f)

        self.ehr = self.ehr[[self.person_id] + selected]
        print(f"[EhrProteomicsRaw] kept {len(selected)} EHR features "
              f"(prevalence >= {min_prevalence:.1%}) for mode={self.mode}")
