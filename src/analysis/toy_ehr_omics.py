"""Synthetic cohort with an EHR embedding and omics, for trying SELECTA without patient data.

- patients fall into clinical subgroups of unequal size (a few large, several rare);
- the EHR embedding places patients of the same subgroup close together; it is what selection uses;
- omics carry a subgroup background and a disease signature that is partly shared and partly
  subgroup-specific;
- the case/control label is known at selection time (case-control design), as are age and sex.

Copied from selecta-al (selecta_al/datasets.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class ToyCohort:
    ehr_embedding: np.ndarray            # (n_patients, embedding_dim): selection features
    omics: np.ndarray                    # (n_patients, n_omics): model features (measured after selection)
    outcomes: pd.DataFrame               # (n_patients, n_diseases): 0/1 labels, one column per disease
    covariates: pd.DataFrame             # age, sex, subgroup
    info: dict = field(default_factory=dict)

    @property
    def n_patients(self):
        return len(self.ehr_embedding)

    def summary(self):
        s = self.covariates.subgroup.value_counts().sort_index()
        prev = self.outcomes.mean()
        return pd.DataFrame({"subgroup size": s}).join(
            self.outcomes.groupby(self.covariates.subgroup).mean().add_prefix("prevalence ")), prev


def make_ehr_omics(n_patients=4000, n_subgroups=10, embedding_dim=32, n_omics=200, n_diseases=1, prevalence=0.12,
                   subgroup_concentration=0.5, specific_proteins=8, specific_effect=1.2, shared_proteins=4,
                   shared_effect=0.5, background_effect=0.8, embedding_noise=0.6, random_state=0):
    """Generate a toy cohort.

    Parameters
    ----------
    n_patients : int
    n_subgroups : int
        Number of latent clinical subgroups; their sizes follow a Dirichlet(`subgroup_concentration`) draw, so a
        small concentration gives a few large and several rare subgroups.
    embedding_dim : int
        Dimension of the EHR embedding.
    n_omics : int
        Number of omics features.
    n_diseases : int
        Number of independent outcomes (diseases); each has its own subgroup risk profile and signature.
    prevalence : float
        Target overall prevalence of each disease.
    specific_proteins, specific_effect : int, float
        Per subgroup and disease, the number of omics features shifted in cases and the size of the shift
        (in SD units): the subgroup-specific part of the signature.
    shared_proteins, shared_effect : int, float
        The part of the signature shared by every subgroup.
    background_effect : float
        SD of the subgroup background shift on 30% of the omics features (no disease information).
    embedding_noise : float
        Within-subgroup spread of the EHR embedding (larger = subgroups overlap more).
    random_state : int
    """
    rng = np.random.default_rng(random_state)
    # subgroup sizes: at least 0.5% of the cohort each
    w = rng.dirichlet(np.full(n_subgroups, subgroup_concentration))
    w = np.maximum(w, 0.005)
    w /= w.sum()
    subgroup = rng.choice(n_subgroups, size=n_patients, p=w)
    # EHR embedding: latent clinical state per subgroup, linearly mapped and lightly non-linear
    latent_dim = 8
    centers = rng.normal(0, 2.0, (n_subgroups, latent_dim))
    z = centers[subgroup] + rng.normal(0, embedding_noise, (n_patients, latent_dim))
    A = rng.normal(0, 1 / np.sqrt(latent_dim), (latent_dim, embedding_dim))
    ehr = np.tanh(z @ A) + rng.normal(0, 0.05, (n_patients, embedding_dim))
    # covariates correlated with subgroups
    age_mean = rng.uniform(45, 75, n_subgroups)
    female_p = rng.uniform(0.3, 0.7, n_subgroups)
    age = np.clip(age_mean[subgroup] + rng.normal(0, 7, n_patients), 18, 95).round()
    sex = np.where(rng.random(n_patients) < female_p[subgroup], "F", "M")
    # omics background
    omics = rng.normal(0, 1, (n_patients, n_omics))
    bg_mask = rng.random(n_omics) < 0.3
    bg = rng.normal(0, background_effect, (n_subgroups, n_omics)) * bg_mask
    omics += bg[subgroup]
    outcomes, signature = {}, {}
    for d in range(n_diseases):
        name = f"disease_{d + 1}"
        # subgroup risk profile, calibrated to the target prevalence
        risk = rng.gamma(0.8, 1.0, n_subgroups)
        base = np.log(risk + 1e-3)
        lo, hi = -15.0, 15.0
        for _ in range(60):
            mid = (lo + hi) / 2
            p = 1 / (1 + np.exp(-(base[subgroup] + mid + 0.03 * (age - 60))))
            lo, hi = (mid, hi) if p.mean() < prevalence else (lo, mid)
        y = (rng.random(n_patients) < p).astype(int)
        # signature: shared + subgroup-specific omics shifts in cases
        shared = rng.choice(n_omics, shared_proteins, replace=False)
        spec = {k: rng.choice(n_omics, specific_proteins, replace=False) for k in range(n_subgroups)}
        sign = rng.choice([-1, 1], n_omics)
        omics[np.ix_(y == 1, shared)] += shared_effect * sign[shared]
        for k in range(n_subgroups):
            rows = np.where((y == 1) & (subgroup == k))[0]
            omics[np.ix_(rows, spec[k])] += specific_effect * sign[spec[k]]
        outcomes[name] = y
        signature[name] = {"shared": shared, "specific": spec}
    cov = pd.DataFrame({"age": age, "sex": sex, "subgroup": subgroup})
    return ToyCohort(ehr_embedding=ehr.astype(np.float32), omics=omics.astype(np.float32),
                     outcomes=pd.DataFrame(outcomes), covariates=cov,
                     info={"subgroup_weights": w, "signature": signature, "random_state": random_state})
