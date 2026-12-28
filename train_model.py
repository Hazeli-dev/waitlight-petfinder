#!/usr/bin/env python3
"""Second Look — Sponsor the Overlooked: long-stay risk model.

Trains a transparent logistic regression that estimates
    P(stay_days > 30)
for a dog or cat at shelter intake / listing time, and exports the weights
to ``model.json`` so the exact same score can be computed in the browser:

    z = intercept
        + age_log1p.coef * ((log1p(age_years) - age_log1p.mean) / age_log1p.std)
        + sum of the active dummy coefficients
    p = 1 / (1 + exp(-z));  score = round(100 * p)

Default data: City of Austin Animal Center open data (data.austintexas.gov,
Socrata datasets wter-evkm = intakes, 9t4d-g238 = outcomes; published by the
City of Austin as public open data). Downloaded via the Socrata API without
an API key, most recent 120,000 rows per file, cached in ``data/``.
PetFinder.my is never scraped.

Retraining on the official PetFinder Adoption Prediction starter file
(once it is legitimately available to the team):

    python train_model.py --starter-csv path/to/train.csv

The starter schema is mapped onto the same product features (see
``load_starter`` and MODEL-CARD.md). If the file does not have the expected
starter columns, the script stops and prints the mapping that is required.

Usage:
    python train_model.py [--starter-csv FILE] [--out-dir DIR] [--force-download]
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import urllib.request
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
HERE = Path(__file__).resolve().parent
INTAKES_URL = ("https://data.austintexas.gov/resource/wter-evkm.csv"
               "?$limit=120000&$order=datetime%20DESC")
OUTCOMES_URL = ("https://data.austintexas.gov/resource/9t4d-g238.csv"
                "?$limit=120000&$order=datetime%20DESC")
DATA_SOURCE = "City of Austin Animal Center open data (data.austintexas.gov)"

# ---------------------------------------------------------------------------
# Feature engineering. Every feature must be knowable at intake/listing time
# and enterable in the product form. No outcome-derived fields are used.
# ---------------------------------------------------------------------------

# Breed-name size proxy for dogs (the Austin data has no weight column).
# Small keywords are checked first so e.g. "Miniature Poodle" and
# "Toy Fox Terrier" are small even though "Poodle"/"Terrier" alone are not.
SMALL_DOG_KEYWORDS = [
    "chihuahua", "dachshund", "pomeranian", "miniature poodle", "toy poodle",
    "toy fox", "toy ", "yorkshire", "yorkie", "maltese", "shih tzu", "pug",
    "boston terrier", "french bulldog", "jack russell", "rat terrier",
    "miniature pinscher", "min pin", "papillon", "havanese", "bichon",
    "cairn", "west highland", "scottish terrier", "lhasa", "pekingese",
    "brussels", "italian greyhound", "miniature schnauzer", "corgi",
    "cavalier", "cocker spaniel", "english toy", "affenpinscher", "chinese crested",
]
# Large / perceived-large breeds. Pit Bull and Staffordshire types are
# classified large deliberately: the product question is how adopters
# perceive the dog, and these are the breeds shelters report as overlooked
# for size. This is a documented proxy, not a measured weight.
LARGE_DOG_KEYWORDS = [
    "pit bull", "staffordshire", "american bulldog", "labrador",
    "golden retriever", "flat-coated retriever", "chesapeake",
    "german shepherd", "rottweiler", "doberman", "great dane",
    "great pyrenees", "mastiff", "boxer", "husky", "malamute", "akita",
    "chow", "saint bernard", "newfoundland", "leonberger", "cane corso",
    "presa", "standard poodle", "pointer", "setter", "weimaraner",
    "vizsla", "rhodesian", "catahoula", "dalmatian", "greyhound",
    "borzoi", "wolfhound", "bloodhound", "coonhound", "anatolian",
    "bernese", "australian shepherd", "border collie", "collie",
    "belgian", "malinois", "shepherd",
]
# Cats are only ever small/medium in the product form; big cat breeds map
# to medium.
MEDIUM_CAT_KEYWORDS = [
    "maine coon", "ragdoll", "norwegian", "siberian", "bengal", "savannah",
    "british shorthair", "chartreux", "ragamuffin", "turkish van",
]

DARK_COAT_WORDS = ["black", "brown", "chocolate", "liver", "seal", "charcoal", "blue"]
LIGHT_COAT_WORDS = ["white", "cream", "tan", "orange", "yellow", "buff",
                    "apricot", "fawn", "gold", "red", "blonde", "wheaten"]
# Intermediate or pattern-only colours (grey, tortie, calico, merle, ...)
# fall through to "mixed": neither clearly dark nor clearly light.

# health_needs encodes intensity/duration of care before the animal is
# adoptable, not only medical severity. Nursing mothers and neonates need
# weeks of sustained care (mother waits until kittens are weaned), so they
# belong in level 2; with the original coding level 1 (dominated by
# Nursing, long-stay rate 0.36) scored above level 2, which is confusing
# in the product form. After this recoding the levels are monotone in the
# data (long-stay rates approx. 0.26 / 0.28 / 0.34 for levels 0/1/2).
HEALTH_SEVERE = {"Sick", "Injured", "Medical", "Med Attn", "Med Urgent",
                 "Neurologic", "Parvo", "Panleuk", "Congenital", "Agonal",
                 "Neonatal", "Nursing"}
HEALTH_MILD = {"Pregnant", "Aged", "Feral", "Behavior", "Other",
               "Unknown"}  # unknown condition is not assumed normal


def parse_age_years(text) -> float:
    """'2 years' / '3 months' / '4 weeks' / '5 days' -> age in years."""
    if not isinstance(text, str):
        return np.nan
    m = re.match(r"\s*(\d+(?:\.\d+)?)\s*(year|month|week|day)", text.lower())
    if not m:
        return np.nan
    value, unit = float(m.group(1)), m.group(2)
    return value * {"year": 1.0, "month": 1 / 12, "week": 7 / 365.25,
                    "day": 1 / 365.25}[unit]


def size_class(species: str, breed) -> str:
    breed = str(breed).lower()
    if species == "cat":
        return "medium" if any(k in breed for k in MEDIUM_CAT_KEYWORDS) else "small"
    if any(k in breed for k in SMALL_DOG_KEYWORDS):
        return "small"
    if any(k in breed for k in LARGE_DOG_KEYWORDS):
        return "large"
    return "medium"  # default for unlisted dog breeds


def coat_class(color) -> str:
    text = str(color).lower()
    dark = any(w in text for w in DARK_COAT_WORDS)
    light = any(w in text for w in LIGHT_COAT_WORDS)
    if dark and light:
        return "mixed"
    if dark:
        return "dark"
    if light:
        return "light"
    return "mixed"  # grey / tortie / calico / tricolor / merle / brindle ...


def health_needs(condition) -> int:
    if condition in HEALTH_SEVERE:
        return 2
    if condition in HEALTH_MILD:
        return 1
    return 0  # Normal (and the 4 'Space' capacity rows: not a health state)


SEX_MAP = {"Neutered Male": "neutered_male", "Spayed Female": "spayed_female",
           "Intact Male": "intact_male", "Intact Female": "intact_female"}
INTAKE_MAP = {"Stray": "stray", "Owner Surrender": "owner_surrender"}

# Design-matrix columns, in export order. Reference levels (coefficient 0):
# dog, small, neutered_male, dark coat, health 0, stray, purebred,
# age bin 1-2 years.
#
# A plain main-effects logistic regression reached CV AUC 0.627 while
# gradient boosting on the same fields reached 0.759 (+0.132): the signal
# is mostly interactions and a non-linear age effect (very young kittens
# wait to be weaned; puppies of the same age leave fast; seniors wait).
# The shipped model is therefore logistic regression PLUS the explicit
# interaction / age-bin terms below, every one of which is a simple
# product of product-form fields and computable exactly in the browser.
# That closes the gap to roughly 0.02 AUC (see MODEL-CARD.md).
BASE_COLUMNS = [
    "age_log1p", "species_cat", "size_medium", "size_large",
    "sex_spayed_female", "sex_intact_male", "sex_intact_female", "sex_unknown",
    "coat_light", "coat_mixed", "health_needs_1", "health_needs_2",
    "intake_owner_surrender", "intake_other", "mixed_breed",
]
COEF_KEYS = BASE_COLUMNS[1:]  # base dummies exported under "coefficients"

# Age bins (years), reference bin "1to2y". Bins are [edge_i, edge_{i+1}).
AGE_BIN_EDGES = [0, 1 / 12, 2 / 12, 3 / 12, 0.5, 1, 2, 4, 7, float("inf")]
AGE_BIN_LABELS = ["lt1mo", "1to2mo", "2to3mo", "3to6mo", "6to12mo",
                  "1to2y", "2to4y", "4to7y", "7yplus"]
AGE_BIN_REFERENCE = "1to2y"
# Interaction age terms use age_c = log1p(age_years) - log(2), i.e. centred
# at age 1 year with a fixed constant (no fitted statistic, no leakage),
# so main effects are interpretable at age 1.
AGE_CENTER = math.log(2)

INTERACTION_COLUMNS = [
    "cat_x_medium", "cat_x_large", "cat_x_age", "cat_x_health_needs_1", "cat_x_health_needs_2",
    "medium_x_age", "large_x_age",
    "cat_x_spayed_female", "cat_x_intact_male", "cat_x_intact_female",
    "cat_x_owner_surrender", "cat_x_intake_other", "cat_x_mixed_breed",
    "cat_x_coat_light", "cat_x_coat_mixed",
    "health_needs_1_x_age", "health_needs_2_x_age", "large_x_health_needs_2",
] + [f"agebin_{lab}" for lab in AGE_BIN_LABELS if lab != AGE_BIN_REFERENCE] \
  + [f"cat_x_agebin_{lab}" for lab in AGE_BIN_LABELS if lab != AGE_BIN_REFERENCE] \
  + ["large_x_young", "medium_x_young", "large_x_adult",
     "health_needs_1_x_young", "health_needs_2_x_young",
     "health_needs_2_x_senior", "intact_x_young", "owner_surrender_x_young"]
FEATURE_COLUMNS = BASE_COLUMNS + INTERACTION_COLUMNS


def age_bin_label(age_years: float) -> str:
    for edge, label in zip(AGE_BIN_EDGES[1:], AGE_BIN_LABELS):
        if age_years < edge:
            return label
    return AGE_BIN_LABELS[-1]


def design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Product-form fields -> numeric design matrix (age NOT yet scaled).

    ``young`` = age < 0.5 years, ``adult`` = 1 <= age < 7, ``senior`` =
    age >= 7. Interaction age terms multiply by
    age_c = log1p(age_years) - log(2).
    """
    X = pd.DataFrame(index=df.index)
    age = df["age_years"].clip(lower=0)
    X["age_log1p"] = np.log1p(age)
    age_c = X["age_log1p"] - AGE_CENTER
    cat = (df["species"] == "cat").astype(float)
    X["species_cat"] = cat
    X["size_medium"] = (df["size"] == "medium").astype(float)
    X["size_large"] = (df["size"] == "large").astype(float)
    for level in ["spayed_female", "intact_male", "intact_female", "unknown"]:
        X[f"sex_{level}"] = (df["sex_neutered"] == level).astype(float)
    X["coat_light"] = (df["coat"] == "light").astype(float)
    X["coat_mixed"] = (df["coat"] == "mixed").astype(float)
    X["health_needs_1"] = (df["health_needs"] == 1).astype(float)
    X["health_needs_2"] = (df["health_needs"] == 2).astype(float)
    X["intake_owner_surrender"] = (df["intake_type"] == "owner_surrender").astype(float)
    X["intake_other"] = (df["intake_type"] == "other").astype(float)
    X["mixed_breed"] = df["mixed_breed"].astype(float)

    # --- interactions -----------------------------------------------------
    X["cat_x_medium"] = cat * X["size_medium"]
    X["cat_x_large"] = cat * X["size_large"]  # all-zero in Austin data
    X["cat_x_age"] = cat * age_c
    X["cat_x_health_needs_1"] = cat * X["health_needs_1"]
    X["cat_x_health_needs_2"] = cat * X["health_needs_2"]
    X["medium_x_age"] = X["size_medium"] * age_c
    X["large_x_age"] = X["size_large"] * age_c
    X["cat_x_spayed_female"] = cat * X["sex_spayed_female"]
    X["cat_x_intact_male"] = cat * X["sex_intact_male"]
    X["cat_x_intact_female"] = cat * X["sex_intact_female"]
    X["cat_x_owner_surrender"] = cat * X["intake_owner_surrender"]
    X["cat_x_intake_other"] = cat * X["intake_other"]
    X["cat_x_mixed_breed"] = cat * X["mixed_breed"]
    X["cat_x_coat_light"] = cat * X["coat_light"]
    X["cat_x_coat_mixed"] = cat * X["coat_mixed"]
    X["health_needs_1_x_age"] = X["health_needs_1"] * age_c
    X["health_needs_2_x_age"] = X["health_needs_2"] * age_c
    X["large_x_health_needs_2"] = X["size_large"] * X["health_needs_2"]

    bins = age.map(age_bin_label)
    for lab in AGE_BIN_LABELS:
        if lab == AGE_BIN_REFERENCE:
            continue
        X[f"agebin_{lab}"] = (bins == lab).astype(float)
        X[f"cat_x_agebin_{lab}"] = cat * X[f"agebin_{lab}"]

    young = (age < 0.5).astype(float)
    adult = ((age >= 1) & (age < 7)).astype(float)
    senior = (age >= 7).astype(float)
    X["large_x_young"] = X["size_large"] * young
    X["medium_x_young"] = X["size_medium"] * young
    X["large_x_adult"] = X["size_large"] * adult
    X["health_needs_1_x_young"] = X["health_needs_1"] * young
    X["health_needs_2_x_young"] = X["health_needs_2"] * young
    X["health_needs_2_x_senior"] = X["health_needs_2"] * senior
    X["intact_x_young"] = (X["sex_intact_male"] + X["sex_intact_female"]) * young
    X["owner_surrender_x_young"] = X["intake_owner_surrender"] * young
    return X[FEATURE_COLUMNS]


# ---------------------------------------------------------------------------
# Data loading: Austin open data (default)
# ---------------------------------------------------------------------------

def download(url: str, path: Path) -> None:
    print(f"Downloading {url} -> {path}")
    req = urllib.request.Request(url, headers={"User-Agent": "second-look-model/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, open(path, "wb") as fh:
        fh.write(resp.read())


def load_austin(data_dir: Path, force: bool = False) -> tuple[pd.DataFrame, dict]:
    """Return one row per stay episode with product features + long_stay."""
    data_dir.mkdir(parents=True, exist_ok=True)
    intakes_path, outcomes_path = data_dir / "intakes.csv", data_dir / "outcomes.csv"
    downloaded = None
    for url, path in [(INTAKES_URL, intakes_path), (OUTCOMES_URL, outcomes_path)]:
        if force or not path.exists():
            download(url, path)
            downloaded = date.today().isoformat()

    intakes = pd.read_csv(intakes_path)
    outcomes = pd.read_csv(outcomes_path)
    # Outcomes mix naive and UTC-offset timestamps; normalise both to UTC.
    for frame in (intakes, outcomes):
        frame["datetime"] = pd.to_datetime(
            frame["datetime"], utc=True, format="mixed").dt.tz_localize(None)
    meta = {
        "source": DATA_SOURCE,
        "intakes_dataset": "wter-evkm", "outcomes_dataset": "9t4d-g238",
        "licence": "City of Austin open data (public domain / open data portal terms)",
        "download_date": downloaded or date.fromtimestamp(
            intakes_path.stat().st_mtime).isoformat() + " (cached file)",
        "intake_rows_downloaded": int(len(intakes)),
        "outcome_rows_downloaded": int(len(outcomes)),
        "intake_date_range": [str(intakes.datetime.min()), str(intakes.datetime.max())],
        "outcome_date_range": [str(outcomes.datetime.min()), str(outcomes.datetime.max())],
    }

    # Dogs and cats only; features come from the intake record (known at
    # listing time). Outcome fields are used ONLY to build the target.
    intakes = intakes[intakes.animal_type.isin(["Dog", "Cat"])].copy()
    outcomes = outcomes[outcomes.animal_type.isin(["Dog", "Cat"])].copy()

    # Keep live-exit outcomes where stay length measures how long the animal
    # waited to leave for a home/partner: Adoption, Transfer (to a rescue
    # partner), Rto-Adopt (finder adopts). Excluded, with reason:
    #  - Return to Owner: exit is driven by the owner searching, not by
    #    adopter demand; these animals were never in the adoptable pool the
    #    product scores. Including them would teach the model that strays
    #    "leave fast" for a reason unrelated to being overlooked.
    #  - Euthanasia / Died / Disposal: stay ended by death, a competing risk,
    #    not slow adoption.
    #  - Missing / Stolen / Lost / Relocate / blank: administrative or loss.
    keep = ["Adoption", "Transfer", "Rto-Adopt"]
    meta["outcome_types_kept"] = keep
    meta["outcome_types_excluded_counts"] = (
        outcomes.loc[~outcomes.outcome_type.isin(keep), "outcome_type"]
        .value_counts(dropna=False).astype(int).to_dict())
    outcomes = outcomes[outcomes.outcome_type.isin(keep)].copy()

    # Match each outcome to the same animal's most recent intake at or
    # before the outcome (one row = one stay episode).
    intakes = intakes.sort_values("datetime").drop_duplicates(
        subset=["animal_id", "datetime"])
    outcomes = outcomes.sort_values("datetime")
    merged = pd.merge_asof(
        outcomes[["animal_id", "datetime", "outcome_type"]].rename(
            columns={"datetime": "outcome_dt"}),
        intakes[["animal_id", "datetime", "animal_type", "intake_type",
                 "intake_condition", "sex_upon_intake", "age_upon_intake",
                 "breed", "color"]].rename(columns={"datetime": "intake_dt"}),
        left_on="outcome_dt", right_on="intake_dt", by="animal_id",
        direction="backward")
    merged = merged.dropna(subset=["intake_dt"])  # intake before download window
    merged["stay_days"] = (merged.outcome_dt - merged.intake_dt).dt.total_seconds() / 86400
    merged = merged[merged.stay_days.between(0, 730)].copy()
    merged["long_stay"] = (merged.stay_days > 30).astype(int)

    df = pd.DataFrame({
        "species": merged.animal_type.str.lower(),
        "age_years": merged.age_upon_intake.map(parse_age_years),
        "sex_neutered": merged.sex_upon_intake.map(SEX_MAP).fillna("unknown"),
        "coat": merged.color.map(coat_class),
        "health_needs": merged.intake_condition.map(health_needs),
        "intake_type": merged.intake_type.map(INTAKE_MAP).fillna("other"),
        "mixed_breed": merged.breed.fillna("").str.contains(r"Mix|/", regex=True).astype(int),
        "breed": merged.breed, "stay_days": merged.stay_days,
        "long_stay": merged.long_stay, "intake_dt": merged.intake_dt,
        "outcome_type": merged.outcome_type,
    })
    df["size"] = [size_class(s, b) for s, b in zip(df.species, df.breed)]
    # Missing age (rare): median imputation, documented; the product form
    # always asks for an age, so no imputation happens in the browser.
    meta["age_missing_imputed_median"] = int(df.age_years.isna().sum())
    df["age_years"] = df.age_years.fillna(df.age_years.median())
    df["age_years"] = df.age_years.clip(0, 30)

    # Right-censoring guard: animals intaked shortly before the last
    # observed outcome can only appear with a short stay (their long-stay
    # counterparts are still in the shelter, outcome-less). Require at
    # least 90 days of follow-up so the >30-day label is observable.
    followup_cutoff = outcomes.datetime.max() - pd.Timedelta(days=90)
    meta["intake_followup_cutoff"] = str(followup_cutoff)
    meta["rows_dropped_insufficient_followup"] = int((df.intake_dt > followup_cutoff).sum())
    df = df[df.intake_dt <= followup_cutoff]

    # sex_unknown is a recording artefact, not a kind of animal: in the
    # raw data it is ~2.9k episodes, ~99% Transfer outcomes with a median
    # stay under a day (mostly neonatal kittens fast-tracked to partners).
    # Keeping it gave coefficient -3.47, i.e. "sex unknown" in the product
    # form would slash an animal's score to near zero. These episodes are
    # excluded from training; the exported sex_unknown coefficient is
    # therefore exactly 0 (neutral: unknown sex carries no information).
    unknown = df[df.sex_neutered == "unknown"]
    meta["sex_unknown_excluded"] = {
        "n": int(len(unknown)),
        "share_transfer": float((unknown.outcome_type == "Transfer").mean()) if len(unknown) else None,
        "median_stay_days": float(unknown.stay_days.median()) if len(unknown) else None,
        "share_cat": float((unknown.species == "cat").mean()) if len(unknown) else None,
        "reason": "fast-track transfer recording artefact; coefficient fixed at 0 (neutral)",
    }
    df = df[df.sex_neutered != "unknown"]
    return df.reset_index(drop=True), meta


# ---------------------------------------------------------------------------
# Data loading: official PetFinder Adoption Prediction starter file
# ---------------------------------------------------------------------------

STARTER_REQUIRED = ["Type", "Age", "Breed1", "Breed2", "Gender", "Color1",
                    "Color2", "MaturitySize", "Sterilized", "Health",
                    "AdoptionSpeed"]
STARTER_MAPPING_HELP = """\
Expected the PetFinder Adoption Prediction starter schema (train.csv) with
columns: Type, Age, Breed1, Breed2, Gender, Color1, Color2, MaturitySize,
Sterilized, Health, AdoptionSpeed. Mapping to product features:
  species      Type 1=dog, 2=cat
  age_years    Age (months) / 12
  size         MaturitySize 1=small, 2=medium, 3=large, 4=extra-large->large
  sex_neutered Gender 1=male, 2=female x Sterilized 1=yes, 2=no, 3=not sure
  coat         Color1/Color2 ids 1 Black,2 Brown (dark); 3 Golden,4 Yellow,
               5 Cream,7 White (light); 6 Gray (mixed); two different
               colours -> mixed
  health_needs Health 1=healthy->0, 2=minor injury->1, 3=serious injury->2
  intake_type  not in starter data -> 'other' for every row (its coefficient
               is then unidentifiable and must be re-estimated on shelter data)
  mixed_breed  Breed2 != 0
  long_stay    AdoptionSpeed >= 3  (3 = adopted in 31-90 days,
               4 = not adopted after 100 days) as the >30-day proxy
If your file has different columns, rename/map them to the starter schema
above first, or train on the default Austin open data instead."""


def load_starter(path: Path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_csv(path)
    missing = [c for c in STARTER_REQUIRED if c not in raw.columns]
    if missing:
        sys.exit(f"--starter-csv: missing columns {missing}.\n{STARTER_MAPPING_HELP}")
    color_dark, color_light = {1, 2}, {3, 4, 5, 7}

    def coat(row):
        cols = {int(row.Color1)} | ({int(row.Color2)} if row.Color2 else set())
        dark, light = bool(cols & color_dark), bool(cols & color_light)
        if dark and light:
            return "mixed"
        return "dark" if dark else "light" if light else "mixed"

    def sex(row):
        # Gender 3 = mixed group listing; Sterilized 3 = not sure.
        if row.Sterilized == 3 or row.Gender not in (1, 2):
            return "unknown"
        male = row.Gender == 1
        if row.Sterilized == 1:
            return "neutered_male" if male else "spayed_female"
        return "intact_male" if male else "intact_female"

    df = pd.DataFrame({
        "species": raw.Type.map({1: "dog", 2: "cat"}),
        "age_years": (raw.Age / 12).clip(0, 30),
        "size": raw.MaturitySize.map({1: "small", 2: "medium", 3: "large", 4: "large"}),
        "sex_neutered": raw.apply(sex, axis=1),
        "coat": raw.apply(coat, axis=1),
        "health_needs": raw.Health.map({1: 0, 2: 1, 3: 2}),
        "intake_type": "other",
        "mixed_breed": (raw.Breed2 != 0).astype(int),
        "long_stay": (raw.AdoptionSpeed >= 3).astype(int),
        "stay_days": np.nan, "intake_dt": pd.NaT,
    }).dropna(subset=["species", "size", "health_needs"]).reset_index(drop=True)
    meta = {"source": "PetFinder Adoption Prediction starter dataset (train.csv)",
            "starter_file": str(path), "rows": int(len(raw)),
            "target_proxy": "AdoptionSpeed >= 3 as long-stay (>30 days) proxy",
            "warning": "intake_type absent in starter data; set to 'other' for all rows"}
    return df, meta


# ---------------------------------------------------------------------------
# Models and evaluation
# ---------------------------------------------------------------------------

def make_logistic(columns=FEATURE_COLUMNS) -> Pipeline:
    """Scaler (age only) inside the pipeline: no leakage across folds."""
    pre = ColumnTransformer(
        [("age", StandardScaler(), ["age_log1p"])], remainder="passthrough")
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000))])


def make_gbm() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
        min_samples_leaf=40, l2_regularization=1.0, random_state=SEED)


def metrics(y, p) -> dict:
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return {"auc": float(roc_auc_score(y, p)),
            "logloss": float(log_loss(y, p)),
            "brier": float(brier_score_loss(y, p))}


def cv_evaluate(make_model, X, y, columns=FEATURE_COLUMNS) -> dict:
    """5-fold stratified CV; returns per-fold metrics + OOF predictions."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    oof = cross_val_predict(make_model(), X[columns], y, cv=cv,
                            method="predict_proba")[:, 1]
    folds = [metrics(y.iloc[test], oof[test]) for _, test in cv.split(X, y)]
    out = {f"{k}_mean": float(np.mean([f[k] for f in folds])) for k in folds[0]}
    out.update({f"{k}_std": float(np.std([f[k] for f in folds])) for k in folds[0]})
    out["oof"] = oof
    return out


def calibration(y, p, n_bins=10) -> dict:
    bins = pd.qcut(p, n_bins, duplicates="drop")
    table = pd.DataFrame({"y": y, "p": p, "bin": bins}).groupby("bin", observed=True).agg(
        n=("y", "size"), mean_pred=("p", "mean"), observed=("y", "mean"))
    ece = float((table.n / table.n.sum() * (table.mean_pred - table.observed).abs()).sum())
    logit = np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    slope_model = LogisticRegression(C=1e6, max_iter=1000).fit(logit.reshape(-1, 1), y)
    return {"ece": ece, "slope": float(slope_model.coef_[0][0]),
            "intercept": float(slope_model.intercept_[0]),
            "bins": table.round(4).to_dict("records")}


def fairness(df: pd.DataFrame, y, p) -> dict:
    work = df.copy()
    work["y"], work["p"] = np.asarray(y), p
    work["age_group"] = pd.cut(work.age_years, [-0.01, 1, 3, 7, 100],
                               labels=["<1y", "1-3y", "3-7y", "7y+"])
    report = {}
    for col in ["species", "age_group", "size"]:
        rows = {}
        for level, grp in work.groupby(col, observed=True):
            rows[str(level)] = {
                "n": int(len(grp)), "prevalence": float(grp.y.mean()),
                "mean_score": float(grp.p.mean()),
                "auc": float(roc_auc_score(grp.y, grp.p)) if grp.y.nunique() > 1 else None,
                "brier": float(brier_score_loss(grp.y, grp.p)),
            }
        report[col] = rows
    return report


def feature_values(inp: dict) -> dict:
    """Product-form input -> {feature name: value} for every model term.

    This is the exact feature builder the browser must implement:
    base dummies, age_c = log1p(age_years) - log(2) interaction products,
    age-bin dummies (reference 1to2y) and young/adult/senior products.
    """
    row = pd.DataFrame([{
        "species": inp["species"], "age_years": inp["age_years"],
        "size": inp["size"], "sex_neutered": inp["sex_neutered"],
        "coat": inp["coat"], "health_needs": inp["health_needs"],
        "intake_type": inp["intake_type"], "mixed_breed": inp["mixed_breed"],
    }])
    return design_matrix(row).iloc[0].to_dict()


def predict_from_json(model: dict, inp: dict) -> float:
    """Reference implementation of the browser formula."""
    feats = feature_values(inp)
    z = model["intercept"]
    z += model["age_log1p"]["coef"] * (
        (math.log1p(inp["age_years"]) - model["age_log1p"]["mean"])
        / model["age_log1p"]["std"])
    z += sum(model["coefficients"][k] * feats[k] for k in COEF_KEYS)
    # cat_x_large is included like every other interaction. In the
    # Austin-trained model it is a derived guardrail (no large cats in
    # training): a hypothetical large cat gets a medium cat's size
    # contribution instead of stacking species_cat + size_large. In
    # starter-trained models large cats exist and it is estimated.
    z += sum(coef * feats.get(name, 0.0)
             for name, coef in model["interactions"].items())
    return 1 / (1 + math.exp(-z))


EXAMPLE_INPUT = {"species": "dog", "age_years": 8, "size": "large",
                 "sex_neutered": "neutered_male", "coat": "mixed",
                 "health_needs": 2, "intake_type": "owner_surrender",
                 "mixed_breed": 1}


def main_austin(args) -> None:
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    df, meta = load_austin(out_dir / "data", force=args.force_download)
    trained_on = DATA_SOURCE

    X, y = design_matrix(df), df["long_stay"]
    prevalence = float(y.mean())
    print(f"Rows: {len(df):,}  long_stay prevalence: {prevalence:.4f}")

    # --- Baselines -------------------------------------------------------
    majority_p = np.full(len(y), prevalence)
    baselines = {"majority": {**metrics(y, majority_p),
                              "note": "constant prevalence; AUC 0.5 by construction"}}
    rule_cols = ["age_log1p", "species_cat"]
    rule_cv = cv_evaluate(lambda: make_logistic(rule_cols), X, y, rule_cols)
    baselines["age_species_rule"] = {k: v for k, v in rule_cv.items() if k != "oof"}

    # --- Candidate models, 5-fold stratified CV --------------------------
    # Logistic uses base + interaction/age-bin terms; GBM gets the base
    # product fields only (trees find their own interactions).
    log_cv = cv_evaluate(make_logistic, X, y)
    gbm_cv = cv_evaluate(make_gbm, X, y, BASE_COLUMNS)
    main_only_cv = cv_evaluate(make_logistic, X, y, BASE_COLUMNS)
    for name, res in [("logistic", log_cv), ("hist_gbm", gbm_cv)]:
        print(f"{name}: CV AUC {res['auc_mean']:.4f}±{res['auc_std']:.4f} "
              f"logloss {res['logloss_mean']:.4f} Brier {res['brier_mean']:.4f}")

    # --- Temporal split: train on older intakes, test on the newest years -
    temporal = None
    if df["intake_dt"].notna().any():
        # Train on intakes before 2023, test on the two most recent
        # complete years (2023-2024). The partial final year is excluded
        # from the test set: its long stays are still censored.
        train_mask = df.intake_dt < "2023-01-01"
        test_mask = (df.intake_dt >= "2023-01-01") & (df.intake_dt < "2025-01-01")
        temporal = {"train_before": "2023-01-01", "test_years": "2023-2024",
                    "n_train": int(train_mask.sum()),
                    "n_test": int(test_mask.sum()),
                    "test_prevalence": float(y[test_mask].mean())}
        for name, make, cols in [("logistic", make_logistic, FEATURE_COLUMNS),
                                 ("hist_gbm", make_gbm, BASE_COLUMNS)]:
            model = make().fit(X.loc[train_mask, cols], y[train_mask])
            p_test = model.predict_proba(X.loc[test_mask, cols])[:, 1]
            temporal[name] = metrics(y[test_mask], p_test)
        print(f"Temporal (test 2023-2024): "
              f"logistic AUC {temporal['logistic']['auc']:.4f}, "
              f"GBM AUC {temporal['hist_gbm']['auc']:.4f}")

    # --- Calibration + fairness on out-of-fold logistic predictions ------
    calib = calibration(y, log_cv["oof"])
    fair = fairness(df, y, log_cv["oof"])
    # Triage view: how much of the long-stay burden sits in the top decile?
    order = np.argsort(-log_cv["oof"])
    top = order[: len(y) // 10]
    triage = {"top_decile_precision": float(y.iloc[top].mean()),
              "top_decile_recall": float(y.iloc[top].sum() / y.sum()),
              "lift_vs_prevalence": float(y.iloc[top].mean() / prevalence)}
    # Score distribution for product threshold-setting: with prevalence
    # ~0.27 a calibrated score rarely exceeds 50, so product levels must
    # be set from these percentiles, not from round numbers like 50/75.
    score_percentiles = {
        f"p{int(q)}": float(np.percentile(100 * log_cv["oof"], q))
        for q in [50, 75, 90, 95, 99]}

    # --- Final model: logistic + interactions on all data ----------------
    # A main-effects-only logistic trailed the GBM by +0.132 AUC, which is
    # a large gap; adding the explicit interaction/age-bin terms closes
    # it to ~0.02 AUC while keeping an exact browser formula and
    # per-factor explanations, so no tree ensemble needs to ship.
    final = make_logistic().fit(X, y)
    scaler: StandardScaler = final.named_steps["pre"].named_transformers_["age"]
    clf: LogisticRegression = final.named_steps["clf"]
    # ColumnTransformer output order: [age_log1p, then passthrough columns
    # in FEATURE_COLUMNS order without age] == FEATURE_COLUMNS order.
    coefs = dict(zip(FEATURE_COLUMNS, clf.coef_[0]))
    interactions = {k: float(coefs[k]) for k in INTERACTION_COLUMNS}
    # Derived guardrail (not estimated; no large cats in training):
    # makes a hypothetical large cat's size contribution equal to a
    # medium cat's instead of species_cat + size_large stacking.
    if X["cat_x_large"].sum() == 0:  # no large cats in this training set
        interactions["cat_x_large"] = float(
            coefs["size_medium"] + coefs["cat_x_medium"] - coefs["size_large"])
    model = {
        "version": "1.0.0",
        "trained_on": trained_on,
        "target": "P(stay_days > 30)",
        "intercept": float(clf.intercept_[0]),
        "age_log1p": {"mean": float(scaler.mean_[0]),
                      "std": float(scaler.scale_[0]),
                      "coef": float(coefs["age_log1p"])},
        "coefficients": {k: float(coefs[k]) for k in COEF_KEYS},
        "interactions": interactions,
        "age_bins": {"edges_years": [0, 1 / 12, 2 / 12, 3 / 12, 0.5, 1, 2, 4, 7],
                     "labels": AGE_BIN_LABELS,
                     "reference": AGE_BIN_REFERENCE,
                     "note": "bin = [edge_i, edge_{i+1}); last bin is >= 7 years"},
        "age_center": AGE_CENTER,
        "reference_levels": {"species": "dog", "size": "small",
                             "sex_neutered": "neutered_male", "coat": "dark",
                             "health_needs": 0, "intake_type": "stray",
                             "mixed_breed": 0},
        "metrics": {
            "cv_auc_mean": log_cv["auc_mean"], "cv_auc_std": log_cv["auc_std"],
            "cv_logloss_mean": log_cv["logloss_mean"],
            "cv_brier_mean": log_cv["brier_mean"],
            "temporal_auc": temporal["logistic"]["auc"] if temporal else None,
            "temporal_logloss": temporal["logistic"]["logloss"] if temporal else None,
            "n_train": int(len(df)), "prevalence_long_stay": prevalence,
        },
        "example": {"input": EXAMPLE_INPUT,
                    "probability": None},  # filled below via browser formula
        # --- extra documentation fields (browser may ignore) ---
        "trained_date": date.today().isoformat(),
        "formula": ("z = intercept + age_log1p.coef*((log1p(age_years)"
                    "-age_log1p.mean)/age_log1p.std) "
                    "+ sum(coefficients[k]*feature[k]) "
                    "+ sum(interactions[k]*feature[k]); "
                    "p = 1/(1+exp(-z)); score = round(100*p). "
                    "feature[] is built from the form fields exactly as in "
                    "train_model.feature_values / MODEL-CARD.md: base "
                    "dummies; age_c = log1p(age_years)-log(2) products "
                    "(cat_x_age, medium_x_age, large_x_age, "
                    "health_needs_*_x_age); age-bin dummies agebin_<label> "
                    "and cat_x_agebin_<label> (reference 1to2y); "
                    "young=age<0.5, adult=1<=age<7, senior=age>=7 "
                    "products; cat_x_large is a derived guardrail applied "
                    "only if species=cat and size=large."),
        "target_definition": ("stay_days = outcome date - most recent prior "
                              "intake date for the same animal; long_stay = "
                              "stay_days > 30; dogs/cats only; stay 0-730 "
                              "days; outcomes Adoption/Transfer/Rto-Adopt only"),
        "data": meta,
        "baselines": baselines,
        "main_effects_only_logistic": {k: v for k, v in main_only_cv.items() if k != "oof"},
        "gbm_comparison": {k: v for k, v in gbm_cv.items() if k != "oof"},
        "score_percentiles_oof": score_percentiles,
        "temporal_split": temporal,
        "calibration_oof": calib,
        "fairness_oof": fair,
        "triage_top_decile_oof": triage,
    }
    model["example"]["probability"] = predict_from_json(model, EXAMPLE_INPUT)
    # Cross-check the exported JSON formula against sklearn on real rows.
    sample = df.sample(200, random_state=SEED)
    json_p = [predict_from_json(model, {
        "species": r.species, "age_years": float(r.age_years), "size": r.size,
        "sex_neutered": r.sex_neutered, "coat": r.coat,
        "health_needs": int(r.health_needs), "intake_type": r.intake_type,
        "mixed_breed": int(r.mixed_breed)}) for r in sample.itertuples()]
    sklearn_p = final.predict_proba(design_matrix(sample))[:, 1]
    assert np.allclose(json_p, sklearn_p, atol=1e-9), "JSON formula mismatch"
    (out_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(f"Wrote {out_dir / 'model.json'}  "
          f"example p = {model['example']['probability']:.6f}")

    write_model_card(out_dir / "MODEL-CARD.md", model, df)
    print(f"Wrote {out_dir / 'MODEL-CARD.md'}")


def _fmt(x, digits=4):
    return "n/a" if x is None else f"{x:.{digits}f}"


def write_model_card(path: Path, m: dict, df: pd.DataFrame) -> None:
    met, base, gbm = m["metrics"], m["baselines"], m["gbm_comparison"]
    temp, calib, fair, tri = (m["temporal_split"], m["calibration_oof"],
                              m["fairness_oof"], m["triage_top_decile_oof"])
    coef_rows = "\n".join(
        f"| `{k}` | {v:+.4f} |" for k, v in m["coefficients"].items())
    inter_rows = "\n".join(
        f"| `{k}` | {v:+.4f} |" for k, v in m["interactions"].items())
    main_only = m["main_effects_only_logistic"]
    pct = m["score_percentiles_oof"]
    calib_rows = "\n".join(
        f"| {b['n']:,} | {b['mean_pred']:.3f} | {b['observed']:.3f} |"
        for b in calib["bins"])
    fair_rows = ""
    for group, rows in fair.items():
        for level, r in rows.items():
            fair_rows += (f"| {group} | {level} | {r['n']:,} | "
                          f"{r['prevalence']:.3f} | {r['mean_score']:.3f} | "
                          f"{_fmt(r['auc'], 3)} | {r['brier']:.4f} |\n")
    temporal_block = "Not available (no intake dates in this training source)."
    if temp:
        temporal_block = (
            f"Train on intakes before {temp['train_before']} (n={temp['n_train']:,}), "
            f"test on intakes in {temp['test_years']} (n={temp['n_test']:,}, "
            f"prevalence {temp['test_prevalence']:.3f}): logistic AUC "
            f"{temp['logistic']['auc']:.4f}, log-loss {temp['logistic']['logloss']:.4f}, "
            f"Brier {temp['logistic']['brier']:.4f}; HistGBM AUC "
            f"{temp['hist_gbm']['auc']:.4f}, log-loss {temp['hist_gbm']['logloss']:.4f}.")
    path.write_text(f"""# Model Card — Second Look long-stay risk model v{m['version']}

## What it predicts

`{m['target']}` — the probability that a dog or cat is still in the shelter
more than 30 days after intake. The product uses it as an *Overlooked score*
(`round(100 × p)`) to decide which animals to lift into sponsorship
campaigns first. It is a triage aid for giving animals **more** attention,
never a reason to give an animal less care.

Trained {m['trained_date']} on: {m['trained_on']}.

Competition context (official, verified after joining as solo
participant, 327 teams at join): PetFinder.my AI Fur Good,
total prize US$100,000, writeup max 2,500 words (max 5 writeups per
team), final deadline 28 Feb 2027 23:59 UTC. Official starter data:
petfinder-adoption-prediction (14,993 labelled profiles, train.csv
6.69 MB, 24 columns) and petfinder-pawpularity-score (9,912 photos).
**Status: the starter train.csv was not yet available in the workspace
when this model was trained**, so v1.0.0 is trained on Austin open
data; `train_model.py --starter-csv train.csv` retrains on the starter
file with the documented mapping (path tested on a synthetic
24-column file, not on official data).

## Data

- Source: {m['data'].get('source', m['trained_on'])}
- Rows after cleaning: **{met['n_train']:,}** stay episodes;
  long-stay prevalence **{met['prevalence_long_stay']:.3f}**.
- Target: {m['target_definition']}.
- Outcome filtering: only Adoption / Transfer / Rto-Adopt are kept.
  Return-to-Owner is excluded because that exit is driven by the owner
  searching, not adopter demand, and those animals were never in the
  adoptable pool; Euthanasia/Died/Disposal are a competing risk (death),
  not slow adoption; Missing/Stolen/Lost/Relocate are administrative.
- Each outcome is matched to the same animal's most recent prior intake
  (`merge_asof` per animal_id), so one row = one stay episode and every
  feature is known at intake/listing time (no outcome leakage).
- Right-censoring guard: episodes intaked less than 90 days before the
  last observed outcome are dropped, so every kept episode had time to
  become a long stay. The partial final year is likewise excluded from
  the temporal test set.
- `sex_unknown` episodes are excluded from training: they are a recording
  artefact (about 2.9k episodes, ~99% Transfer, median stay under a day,
  mostly neonatal kittens fast-tracked to partners), not a kind of animal
  a shelter lists. Keeping them produced coefficient -3.47, which would
  have slashed the product score of any animal whose sex is unknown to
  near zero. The exported `sex_unknown` coefficient is exactly 0
  (neutral: unknown sex carries no information). Exact counts are in
  `model.json` under `data.sex_unknown_excluded`.
- Download details, row counts and date ranges are recorded in
  `model.json` under `data`. PetFinder.my was not scraped.

## Features (all enterable in the product form)

| Feature | Values | Notes |
|---|---|---|
| species | dog / cat | reference: dog |
| age_years | number | `log1p`, then standardised (mean {m['age_log1p']['mean']:.4f}, std {m['age_log1p']['std']:.4f} on log1p scale) |
| size | small / medium / large | breed-name keyword proxy (no weight in source data); cats are small/medium only. Pit Bull / Staffordshire types count as large (perceived size). Unlisted dog breeds default to medium. |
| sex_neutered | neutered_male (ref) / spayed_female / intact_male / intact_female / unknown | as recorded at intake; unknown coefficient fixed at 0 (see Data) |
| coat | dark (ref) / light / mixed | parsed from colour text: black/brown/chocolate/blue… = dark; white/cream/tan/orange… = light; both, or grey/tortie/calico/merle-type patterns = mixed |
| health_needs | 0 normal (ref) / 1 mild / 2 sustained care | intensity/duration of care before adoptable. Normal→0; Pregnant/Aged/Feral/Behavior/Other/Unknown→1; Sick/Injured/Medical/Neurologic/Parvo/Neonatal/**Nursing**→2. Nursing mothers wait until kittens are weaned (long-stay rate 0.36); coding Nursing as mild made level 1 score above level 2, so it sits in level 2 and the levels are monotone in the data (≈0.26/0.28/0.34). Form label should read "needs sustained care", not only "severe". |
| intake_type | stray (ref) / owner_surrender / other | other = Public Assist, Abandoned, Wildlife, Euthanasia Request |
| mixed_breed | 0 / 1 | breed contains "Mix" or "/" |

## Model choice

Regularised logistic regression (C=1.0, age scaler inside the CV
pipeline) **plus explicit interaction and age-bin terms**, every one a
simple product of product-form fields.

Why the extra terms: a main-effects-only logistic regression reached CV
AUC {main_only['auc_mean']:.4f} while HistGradientBoosting on the same
base fields reached {gbm['auc_mean']:.4f} — a gap of
{gbm['auc_mean'] - main_only['auc_mean']:+.4f} AUC, which is large. The
signal is mostly interactions and a non-linear age effect: kittens under
2 months wait to be weaned, puppies of the same age leave fast, cats and
dogs respond differently to size/health/sex, and seniors wait longer.
Adding species×size, species×age, species×health, size×age, fine age
bins per species and young/adult/senior products (full list under
Coefficients) brings the logistic model to CV AUC
{met['cv_auc_mean']:.4f}, within {gbm['auc_mean'] - met['cv_auc_mean']:.4f}
of the GBM, while keeping an exact browser formula and per-factor
explanations. Shipping a tree ensemble for the remaining gap was
considered and rejected: it would cost the exact-formula transparency
the product's factor explanations rely on, for ~0.02 AUC.

## Metrics (5-fold stratified CV, seed {SEED})

| Model | AUC | Log-loss | Brier |
|---|---|---|---|
| Majority baseline (constant prevalence) | 0.5000 | {base['majority']['logloss']:.4f} | {base['majority']['brier']:.4f} |
| Age + species rule (2-feature logistic) | {base['age_species_rule']['auc_mean']:.4f} ± {base['age_species_rule']['auc_std']:.4f} | {base['age_species_rule']['logloss_mean']:.4f} | {base['age_species_rule']['brier_mean']:.4f} |
| Logistic, main effects only | {main_only['auc_mean']:.4f} ± {main_only['auc_std']:.4f} | {main_only['logloss_mean']:.4f} | {main_only['brier_mean']:.4f} |
| **Logistic + interactions (shipped)** | **{met['cv_auc_mean']:.4f} ± {met['cv_auc_std']:.4f}** | **{met['cv_logloss_mean']:.4f}** | **{met['cv_brier_mean']:.4f}** |
| HistGradientBoosting (base fields) | {gbm['auc_mean']:.4f} ± {gbm['auc_std']:.4f} | {gbm['logloss_mean']:.4f} | {gbm['brier_mean']:.4f} |

Temporal split: {temporal_block}

Triage view (out-of-fold): the top-scored decile of animals contains
{tri['top_decile_recall']:.1%} of all long stays, at
{tri['top_decile_precision']:.1%} precision
({tri['lift_vs_prevalence']:.1f}× the base rate).

Score distribution (out-of-fold, score = round(100p)): median
{pct['p50']:.0f}, p75 {pct['p75']:.0f}, p90 {pct['p90']:.0f},
p95 {pct['p95']:.0f}, p99 {pct['p99']:.0f}. With prevalence
{met['prevalence_long_stay']:.2f} a calibrated score rarely exceeds 50,
so product levels/thresholds should be set from these percentiles
(e.g. "high" near the p90), not from round numbers like 50/75.

## Calibration (out-of-fold)

ECE {calib['ece']:.4f}; calibration slope {calib['slope']:.3f},
intercept {calib['intercept']:+.3f} (ideal: slope 1, intercept 0).

| Bin n | Mean predicted | Observed rate |
|---|---|---|
{calib_rows}

## Fairness / error analysis (out-of-fold)

Mean score tracks each group's actual long-stay prevalence; within-group
AUC shows the model still ranks animals inside every group, not only
between groups. Older, larger and health-needs animals score higher
because they genuinely wait longer — in this product that is the point:
the score directs sponsorship attention *toward* them.

| Grouping | Level | n | Prevalence | Mean score | AUC | Brier |
|---|---|---|---|---|---|---|
{fair_rows}
## Coefficients

Intercept {m['intercept']:+.4f}; age term: coef {m['age_log1p']['coef']:+.4f}
on standardised log1p(age_years).

| Base dummy | Coefficient |
|---|---|
{coef_rows}

Interaction / age-bin terms (main effects above are at the reference
interaction values: age 1 year for `*_x_age` terms, age bin 1-2y).
`cat_x_large` is a derived guardrail, not estimated (no large cats in
training): it makes a hypothetical large cat's size contribution equal
to a medium cat's instead of stacking `species_cat + size_large`. The
form should still restrict cats to small/medium.

| Interaction term | Coefficient |
|---|---|
{inter_rows}

## Using model.json in the browser (exact formula)

Build the feature map from the form fields, then take the dot product.
`age_c = log1p(age_years) - log(2)`; age bins are
`[0, 1/12, 2/12, 3/12, 0.5, 1, 2, 4, 7, ∞)` years with labels
`lt1mo, 1to2mo, 2to3mo, 3to6mo, 6to12mo, 1to2y (reference), 2to4y,
4to7y, 7yplus`; `young = age < 0.5`, `adult = 1 <= age < 7`,
`senior = age >= 7`.

```js
function buildFeatures({{species, age_years, size, sex_neutered, coat,
                        health_needs, intake_type, mixed_breed}}) {{
  const f = {{}};
  const cat = species === 'cat' ? 1 : 0;
  const age_c = Math.log1p(age_years) - Math.log(2);
  f.species_cat = cat;
  f.size_medium = size === 'medium' ? 1 : 0;
  f.size_large = size === 'large' ? 1 : 0;
  for (const s of ['spayed_female','intact_male','intact_female','unknown'])
    f['sex_' + s] = sex_neutered === s ? 1 : 0;
  f.coat_light = coat === 'light' ? 1 : 0;
  f.coat_mixed = coat === 'mixed' ? 1 : 0;
  f.health_needs_1 = health_needs === 1 ? 1 : 0;
  f.health_needs_2 = health_needs === 2 ? 1 : 0;
  f.intake_owner_surrender = intake_type === 'owner_surrender' ? 1 : 0;
  f.intake_other = intake_type === 'other' ? 1 : 0;
  f.mixed_breed = mixed_breed ? 1 : 0;
  // interactions
  f.cat_x_medium = cat * f.size_medium;
  f.cat_x_age = cat * age_c;
  f.cat_x_health_needs_1 = cat * f.health_needs_1;
  f.cat_x_health_needs_2 = cat * f.health_needs_2;
  f.medium_x_age = f.size_medium * age_c;
  f.large_x_age = f.size_large * age_c;
  f.cat_x_spayed_female = cat * f.sex_spayed_female;
  f.cat_x_intact_male = cat * f.sex_intact_male;
  f.cat_x_intact_female = cat * f.sex_intact_female;
  f.cat_x_owner_surrender = cat * f.intake_owner_surrender;
  f.cat_x_intake_other = cat * f.intake_other;
  f.cat_x_mixed_breed = cat * f.mixed_breed;
  f.cat_x_coat_light = cat * f.coat_light;
  f.cat_x_coat_mixed = cat * f.coat_mixed;
  f.health_needs_1_x_age = f.health_needs_1 * age_c;
  f.health_needs_2_x_age = f.health_needs_2 * age_c;
  f.large_x_health_needs_2 = f.size_large * f.health_needs_2;
  // age bins (reference 1to2y contributes 0)
  const edges = [1/12, 2/12, 3/12, 0.5, 1, 2, 4, 7];
  const labels = ['lt1mo','1to2mo','2to3mo','3to6mo','6to12mo',
                  '1to2y','2to4y','4to7y','7yplus'];
  let bin = '7yplus';
  for (let i = 0; i < edges.length; i++)
    if (age_years < edges[i]) {{ bin = labels[i]; break; }}
  if (bin !== '1to2y') {{
    f['agebin_' + bin] = 1;
    f['cat_x_agebin_' + bin] = cat;
  }}
  // young / adult / senior products
  const young = age_years < 0.5 ? 1 : 0;
  const adult = age_years >= 1 && age_years < 7 ? 1 : 0;
  const senior = age_years >= 7 ? 1 : 0;
  f.large_x_young = f.size_large * young;
  f.medium_x_young = f.size_medium * young;
  f.large_x_adult = f.size_large * adult;
  f.health_needs_1_x_young = f.health_needs_1 * young;
  f.health_needs_2_x_young = f.health_needs_2 * young;
  f.health_needs_2_x_senior = f.health_needs_2 * senior;
  f.intact_x_young = (f.sex_intact_male + f.sex_intact_female) * young;
  f.owner_surrender_x_young = f.intake_owner_surrender * young;
  // derived guardrail, only if a large cat is entered anyway
  f.cat_x_large = cat * f.size_large;
  return f;
}}

function predict(model, input) {{
  const f = buildFeatures(input);
  let z = model.intercept
    + model.age_log1p.coef * ((Math.log1p(input.age_years)
        - model.age_log1p.mean) / model.age_log1p.std);
  for (const [k, v] of Object.entries(model.coefficients)) z += v * (f[k] || 0);
  for (const [k, v] of Object.entries(model.interactions)) z += v * (f[k] || 0);
  const p = 1 / (1 + Math.exp(-z));
  return {{ probability: p, score: Math.round(100 * p) }};
}}
```

Cross-check: input `{json.dumps(m['example']['input'])}`
must give p = {m['example']['probability']:.6f} (score
{round(100 * m['example']['probability'])}). The same example is stored in
`model.json` under `example`.

## Limitations

- Trained on one US municipal shelter (Austin, Texas). Transfer to
  Malaysian shelters/rescuers is an assumption, not a measured fact;
  retrain on the official PetFinder starter data (see notebook) and,
  ideally, on partner-shelter data before making accuracy claims there.
- Size is a breed-name proxy, not measured weight; mixes inherit the named
  breed's class; unlisted dog breeds default to medium.
- Animals still in the shelter at data download have no outcome and are
  excluded (right-censoring), which slightly under-represents the longest
  stays. Competing risks (death, return-to-owner) are excluded rather
  than modelled.
- The same animal can contribute several stay episodes; CV folds are
  stratified by episode, not grouped by animal, so CV is mildly optimistic.
- Profile quality (photos, description, listing effort) is not in this
  data and not in the model — a good profile can beat the score, which is
  exactly the behaviour the product wants to encourage.
- AUC ≈ {met['cv_auc_mean']:.2f} is useful triage, not a verdict on an
  individual animal. Never present the score as a certain outcome.

## Retraining

```bash
python train_model.py                    # Austin open data (cached in data/)
python train_model.py --force-download   # refresh the cache
python train_model.py --starter-csv train.csv   # official PetFinder starter
```
""")
# ---------------------------------------------------------------------------
# Official PetFinder Adoption Prediction starter data (PRIMARY model, v2)
# ---------------------------------------------------------------------------
# Target: long_stay = AdoptionSpeed >= 3. AdoptionSpeed coding:
# 0 = adopted same day, 1 = 1-7 days, 2 = 8-30 days, 3 = 31-90 days,
# 4 = not adopted after 100 days. So >=3 means "not adopted within
# 30 days" (prevalence ~0.497), matching the product's overlooked
# definition. Sensitivity with target ==4 is reported alongside.
# intake_type does not exist in the starter data and is NOT a feature.
# PetID/RescuerID/Name/State are not features (State has no label file
# available; it is used only for group prevalence analysis).
# Colour codes use the competition codebook (1 Black, 2 Brown, 3 Golden,
# 4 Yellow, 5 Cream, 6 Gray, 7 White); ColorLabels.csv was not available
# in the workspace, so this mapping is documented as awaiting label-file
# verification. All features are known at listing time (no leakage).

STARTER_NUMERIC = ["age_months_log1p", "fee_log1p", "quantity_log1p",
                   "photo_amt_log1p", "description_words_log1p"]
STARTER_AGE_BIN_EDGES = [0, 2, 6, 12, 24, 60, float("inf")]  # months
STARTER_AGE_BIN_LABELS = ["lt2mo", "2to6mo", "6to12mo", "1to2y", "2to5y", "5yplus"]
STARTER_AGE_BIN_REFERENCE = "1to2y"
STARTER_AGE_CENTER = math.log1p(12)  # age_c centred at 12 months

FORM_FIELDS = [
    {"name": "species", "type": "enum", "values": ["dog", "cat"]},
    {"name": "age_months", "type": "number", "min": 0,
     "notes": "age in months (starter Age); capped at 240 in the model"},
    {"name": "size", "type": "enum", "values": ["small", "medium", "large"],
     "notes": "MaturitySize 1/2/3; 4 extra-large merged into large"},
    {"name": "sex_neutered", "type": "enum",
     "values": ["neutered_male", "spayed_female", "intact_male",
                "intact_female", "unknown"],
     "notes": "Gender x Sterilized; unknown = mixed group or not sure"},
    {"name": "coat", "type": "enum", "values": ["dark", "light", "mixed"],
     "notes": "from Color1/Color2 codebook mapping (see MODEL-CARD)"},
    {"name": "health_needs", "type": "enum", "values": [0, 1, 2],
     "notes": "Health 1 healthy->0, 2 minor injury->1, 3 serious injury->2"},
    {"name": "mixed_breed", "type": "enum", "values": [0, 1],
     "notes": "Breed2 != 0 or Breed1 is Mixed Breed (307)"},
    {"name": "fur_length", "type": "enum", "values": ["short", "medium", "long"]},
    {"name": "vaccinated", "type": "enum", "values": ["yes", "no", "not_sure"]},
    {"name": "dewormed", "type": "enum", "values": ["yes", "no", "not_sure"]},
    {"name": "quantity", "type": "integer", "min": 1,
     "notes": "number of pets in the listing"},
    {"name": "fee", "type": "number", "min": 0, "notes": "adoption fee (RM)"},
    {"name": "photo_amt", "type": "integer", "min": 0},
    {"name": "video_amt", "type": "integer", "min": 0},
    {"name": "description_words", "type": "integer", "min": 0,
     "notes": "word count of the listing description"},
]

EXAMPLE_INPUT_STARTER = {
    "species": "dog", "age_months": 96, "size": "large",
    "sex_neutered": "neutered_male", "coat": "mixed", "health_needs": 2,
    "mixed_breed": 1, "fur_length": "medium", "vaccinated": "yes",
    "dewormed": "yes", "quantity": 1, "fee": 0, "photo_amt": 2,
    "video_amt": 0, "description_words": 40}


def load_starter_v2(path: Path, breed_labels: Path | None = None):
    """Official starter train.csv -> product-form fields + long_stay."""
    raw = pd.read_csv(path)
    missing = [c for c in STARTER_REQUIRED if c not in raw.columns]
    if missing:
        sys.exit(f"--starter-csv: missing columns {missing}.\n{STARTER_MAPPING_HELP}")
    dark = raw.Color1.isin([1, 2]) | raw.Color2.isin([1, 2])
    light = raw.Color1.isin([3, 4, 5, 7]) | raw.Color2.isin([3, 4, 5, 7])
    coat = np.where(dark & light, "mixed",
                    np.where(dark, "dark", np.where(light, "light", "mixed")))
    sex = np.select(
        [(raw.Sterilized == 3) | ~raw.Gender.isin([1, 2]),
         (raw.Sterilized == 1) & (raw.Gender == 1),
         (raw.Sterilized == 1) & (raw.Gender == 2),
         (raw.Sterilized == 2) & (raw.Gender == 1)],
        ["unknown", "neutered_male", "spayed_female", "intact_male"],
        default="intact_female")
    desc_words = raw.Description.fillna("").str.split().str.len()
    df = pd.DataFrame({
        "species": raw.Type.map({1: "dog", 2: "cat"}),
        "age_months": raw.Age.clip(0, 240),
        "age_years": raw.Age.clip(0, 240) / 12,  # for fairness grouping
        "size": raw.MaturitySize.map({1: "small", 2: "medium", 3: "large", 4: "large"}),
        "sex_neutered": sex,
        "coat": coat,
        "health_needs": raw.Health.map({1: 0, 2: 1, 3: 2}),
        "mixed_breed": ((raw.Breed2 != 0) | (raw.Breed1 == 307)).astype(int),
        "fur_length": raw.FurLength.map({1: "short", 2: "medium", 3: "long"}),
        "vaccinated": raw.Vaccinated.map({1: "yes", 2: "no", 3: "not_sure"}),
        "dewormed": raw.Dewormed.map({1: "yes", 2: "no", 3: "not_sure"}),
        "quantity": raw.Quantity.clip(1, 20),
        "fee": raw.Fee.clip(0, 3000),
        "photo_amt": raw.PhotoAmt.fillna(0).clip(0, 30),
        "video_amt": raw.VideoAmt.fillna(0),
        "description_words": desc_words,
        "adoption_speed": raw.AdoptionSpeed,
        "long_stay": (raw.AdoptionSpeed >= 3).astype(int),
        "state_code": raw.State, "breed1": raw.Breed1,
    }).dropna(subset=["species", "size", "health_needs", "fur_length",
                      "vaccinated", "dewormed"]).reset_index(drop=True)
    meta = {
        "source": "PetFinder Adoption Prediction starter dataset (train.csv)",
        "starter_file": str(path), "rows": int(len(raw)),
        "adoption_speed_distribution": raw.AdoptionSpeed.value_counts()
            .sort_index().astype(int).to_dict(),
        "target": "long_stay = AdoptionSpeed >= 3 (not adopted within 30 days)",
        "colour_mapping": ("competition codebook 1 Black,2 Brown (dark); "
                           "3 Golden,4 Yellow,5 Cream,7 White (light); "
                           "6 Gray (mixed); ColorLabels.csv not available "
                           "in workspace - awaiting label-file verification"),
        "state_labels": "StateLabels.csv not available; State not a feature",
        "intake_type": "not present in starter data; dropped from the model",
    }
    if breed_labels and Path(breed_labels).exists():
        bl = pd.read_csv(breed_labels)
        meta["breed_labels_file"] = str(breed_labels)
        meta["breed_labels_rows"] = int(len(bl))
        top = raw.Breed1.value_counts().head(10)
        names = bl.set_index("BreedID").BreedName
        meta["top_breeds"] = {str(names.get(i, i)): int(c) for i, c in top.items()}
    return df, meta


def starter_age_bin(age_months: float) -> str:
    for edge, label in zip(STARTER_AGE_BIN_EDGES[1:], STARTER_AGE_BIN_LABELS):
        if age_months < edge:
            return label
    return STARTER_AGE_BIN_LABELS[-1]


def design_matrix_starter(df: pd.DataFrame) -> pd.DataFrame:
    """Product-form fields -> design matrix (numeric terms unscaled)."""
    X = pd.DataFrame(index=df.index)
    X["age_months_log1p"] = np.log1p(df.age_months.clip(0, 240))
    X["fee_log1p"] = np.log1p(df.fee.clip(lower=0))
    X["quantity_log1p"] = np.log1p(df.quantity.clip(lower=1))
    X["photo_amt_log1p"] = np.log1p(df.photo_amt.clip(lower=0))
    X["description_words_log1p"] = np.log1p(df.description_words.clip(lower=0))
    age_c = X["age_months_log1p"] - STARTER_AGE_CENTER
    cat = (df.species == "cat").astype(float)
    X["species_cat"] = cat
    X["size_medium"] = (df["size"] == "medium").astype(float)
    X["size_large"] = (df["size"] == "large").astype(float)
    for level in ["spayed_female", "intact_male", "intact_female", "unknown"]:
        X[f"sex_{level}"] = (df.sex_neutered == level).astype(float)
    X["coat_light"] = (df.coat == "light").astype(float)
    X["coat_mixed"] = (df.coat == "mixed").astype(float)
    X["health_needs_1"] = (df.health_needs == 1).astype(float)
    X["health_needs_2"] = (df.health_needs == 2).astype(float)
    X["mixed_breed"] = df.mixed_breed.astype(float)
    X["fur_medium"] = (df.fur_length == "medium").astype(float)
    X["fur_long"] = (df.fur_length == "long").astype(float)
    for name in ["vaccinated", "dewormed"]:
        X[f"{name}_no"] = (df[name] == "no").astype(float)
        X[f"{name}_not_sure"] = (df[name] == "not_sure").astype(float)
    X["no_photo"] = (df.photo_amt == 0).astype(float)
    X["has_video"] = (df.video_amt > 0).astype(float)
    X["fee_free"] = (df.fee == 0).astype(float)
    X["litter"] = (df.quantity > 1).astype(float)
    X["desc_short"] = (df.description_words < 10).astype(float)
    base = list(X.columns)
    # interactions / age bins
    X["cat_x_medium"] = cat * X.size_medium
    X["cat_x_large"] = cat * X.size_large
    X["cat_x_age"] = cat * age_c
    X["medium_x_age"] = X.size_medium * age_c
    X["large_x_age"] = X.size_large * age_c
    X["cat_x_health_needs_1"] = cat * X.health_needs_1
    X["cat_x_health_needs_2"] = cat * X.health_needs_2
    for level in ["spayed_female", "intact_male", "intact_female", "unknown"]:
        X[f"cat_x_{level}"] = cat * X[f"sex_{level}"]
    bins = df.age_months.map(starter_age_bin)
    for lab in STARTER_AGE_BIN_LABELS:
        if lab == STARTER_AGE_BIN_REFERENCE:
            continue
        X[f"agebin_{lab}"] = (bins == lab).astype(float)
        X[f"cat_x_agebin_{lab}"] = cat * X[f"agebin_{lab}"]
    X["cat_x_no_photo"] = cat * X.no_photo
    X["cat_x_vaccinated_no"] = cat * X.vaccinated_no
    X["cat_x_fur_long"] = cat * X.fur_long
    X["cat_x_mixed_breed"] = cat * X.mixed_breed
    X["young_x_no_photo"] = (df.age_months < 6).astype(float) * X.no_photo
    return X, base


def make_logistic_starter(columns) -> Pipeline:
    numeric = [c for c in STARTER_NUMERIC if c in columns]
    pre = ColumnTransformer([("num", StandardScaler(), numeric)],
                            remainder="passthrough")
    return Pipeline([("pre", pre),
                     ("clf", LogisticRegression(C=1.0, max_iter=1000))])


def feature_values_starter(inp: dict) -> dict:
    row = pd.DataFrame([inp])
    X, _ = design_matrix_starter(row)
    return X.iloc[0].to_dict()


def predict_from_json_starter(model: dict, inp: dict) -> float:
    """Reference implementation of the v2 browser formula."""
    feats = feature_values_starter(inp)
    z = model["intercept"]
    for name, term in model["numeric_terms"].items():
        z += term["coef"] * ((feats[name] - term["mean"]) / term["std"])
    z += sum(coef * feats.get(k, 0.0)
             for k, coef in model["coefficients"].items())
    z += sum(coef * feats.get(k, 0.0)
             for k, coef in model["interactions"].items())
    return 1 / (1 + math.exp(-z))


def main_starter(args) -> None:
    from sklearn.model_selection import train_test_split
    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    df, meta = load_starter_v2(args.starter_csv, args.breed_labels)
    X, base_cols = design_matrix_starter(df)
    all_cols = list(X.columns)
    inter_cols = [c for c in all_cols if c not in base_cols]
    y = df["long_stay"]
    prevalence = float(y.mean())
    print(f"Rows: {len(df):,}  long_stay (AdoptionSpeed>=3) prevalence: "
          f"{prevalence:.4f}")

    majority = metrics(y, np.full(len(y), prevalence))
    rule_cols = ["age_months_log1p", "species_cat"]
    rule_cv = cv_evaluate(lambda: make_logistic_starter(rule_cols), X, y, rule_cols)
    main_only_cv = cv_evaluate(lambda: make_logistic_starter(base_cols), X, y, base_cols)
    log_cv = cv_evaluate(lambda: make_logistic_starter(all_cols), X, y, all_cols)
    gbm_cv = cv_evaluate(make_gbm, X, y, base_cols)
    for name, res in [("logistic+interactions", log_cv), ("hist_gbm", gbm_cv)]:
        print(f"{name}: CV AUC {res['auc_mean']:.4f}±{res['auc_std']:.4f} "
              f"logloss {res['logloss_mean']:.4f} Brier {res['brier_mean']:.4f}")

    # Stratified holdout (20%) as a second, simpler check.
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=y)
    holdout = {}
    for name, make, cols in [("logistic", lambda: make_logistic_starter(all_cols), all_cols),
                             ("hist_gbm", make_gbm, base_cols)]:
        m = make().fit(X_tr[cols], y_tr)
        holdout[name] = metrics(y_te, m.predict_proba(X_te[cols])[:, 1])
    holdout["n_test"] = int(len(y_te))

    # Sensitivity: stricter target AdoptionSpeed == 4.
    y4 = (df.adoption_speed == 4).astype(int)
    sens_cv = cv_evaluate(lambda: make_logistic_starter(all_cols), X, y4, all_cols)
    sensitivity = {"target": "AdoptionSpeed == 4",
                   "prevalence": float(y4.mean()),
                   **{k: v for k, v in sens_cv.items() if k != "oof"}}

    calib = calibration(y, log_cv["oof"])
    fair = fairness(df, y, log_cv["oof"])
    order = np.argsort(-log_cv["oof"])
    top = order[: len(y) // 10]
    triage = {"top_decile_precision": float(y.iloc[top].mean()),
              "top_decile_recall": float(y.iloc[top].sum() / y.sum()),
              "lift_vs_prevalence": float(y.iloc[top].mean() / prevalence)}
    percentiles = {f"p{q}": float(np.percentile(100 * log_cv["oof"], q))
                   for q in [50, 75, 90, 95, 99]}

    final = make_logistic_starter(all_cols).fit(X, y)
    scaler = final.named_steps["pre"].named_transformers_["num"]
    clf = final.named_steps["clf"]
    # Transformer output order: numeric terms first, then the rest in
    # design-matrix order.
    ordered = STARTER_NUMERIC + [c for c in all_cols if c not in STARTER_NUMERIC]
    coefs = dict(zip(ordered, clf.coef_[0]))
    dummy_cols = [c for c in base_cols if c not in STARTER_NUMERIC]
    model = {
        "version": "2.0.0",
        "trained_on": "PetFinder Adoption Prediction starter dataset (train.csv)",
        "target": "P(AdoptionSpeed >= 3)",
        "target_definition": ("AdoptionSpeed 3 = adopted in 31-90 days, "
                              "4 = not adopted after 100 days; label = not "
                              "adopted within 30 days"),
        "intercept": float(clf.intercept_[0]),
        "numeric_terms": {
            name: {"mean": float(scaler.mean_[i]),
                   "std": float(scaler.scale_[i]),
                   "coef": float(coefs[name]),
                   "transform": "log1p, then (x-mean)/std"}
            for i, name in enumerate(STARTER_NUMERIC)},
        "coefficients": {k: float(coefs[k]) for k in dummy_cols},
        "interactions": {k: float(coefs[k]) for k in inter_cols},
        "age_bins": {"edges_months": [0, 2, 6, 12, 24, 60],
                     "labels": STARTER_AGE_BIN_LABELS,
                     "reference": STARTER_AGE_BIN_REFERENCE,
                     "note": "bin = [edge_i, edge_{i+1}); last bin >= 60 months"},
        "age_center": STARTER_AGE_CENTER,
        "reference_levels": {"species": "dog", "size": "small",
                             "sex_neutered": "neutered_male", "coat": "dark",
                             "health_needs": 0, "mixed_breed": 0,
                             "fur_length": "short", "vaccinated": "yes",
                             "dewormed": "yes"},
        "form_fields": FORM_FIELDS,
        "metrics": {"cv_auc_mean": log_cv["auc_mean"],
                    "cv_auc_std": log_cv["auc_std"],
                    "cv_logloss_mean": log_cv["logloss_mean"],
                    "cv_brier_mean": log_cv["brier_mean"],
                    "holdout_auc": holdout["logistic"]["auc"],
                    "holdout_logloss": holdout["logistic"]["logloss"],
                    "n_train": int(len(df)),
                    "prevalence_long_stay": prevalence},
        "example": {"input": EXAMPLE_INPUT_STARTER, "probability": None},
        "trained_date": date.today().isoformat(),
        "formula": ("feature[] built from form fields as in MODEL-CARD.md "
                    "(numeric log1p terms; base dummies; interactions with "
                    "age_c=log1p(age_months)-log1p(12); age-bin dummies "
                    "reference 1to2y; no_photo/has_video/fee_free/litter/"
                    "desc_short derived dummies). z = intercept + "
                    "sum(numeric_terms[k].coef*(feature[k]-mean)/std) + "
                    "sum(coefficients[k]*feature[k]) + "
                    "sum(interactions[k]*feature[k]); "
                    "p = 1/(1+exp(-z)); score = round(100*p)"),
        "data": meta,
        "baselines": {"majority": majority,
                      "age_species_rule": {k: v for k, v in rule_cv.items() if k != "oof"}},
        "main_effects_only_logistic": {k: v for k, v in main_only_cv.items() if k != "oof"},
        "gbm_comparison": {k: v for k, v in gbm_cv.items() if k != "oof"},
        "holdout": holdout,
        "sensitivity_target_eq4": sensitivity,
        "score_percentiles_oof": percentiles,
        "calibration_oof": calib,
        "fairness_oof": fair,
        "triage_top_decile_oof": triage,
    }
    model["example"]["probability"] = predict_from_json_starter(
        model, EXAMPLE_INPUT_STARTER)
    sample = df.sample(200, random_state=SEED)
    json_p = [predict_from_json_starter(model, {
        k: (float(r[k]) if k in ("age_months", "fee") else
            int(r[k]) if k in ("health_needs", "mixed_breed", "quantity",
                               "photo_amt", "video_amt", "description_words")
            else r[k])
        for k in [f["name"] for f in FORM_FIELDS]})
        for _, r in sample.iterrows()]
    sklearn_p = final.predict_proba(design_matrix_starter(sample)[0])[:, 1]
    assert np.allclose(json_p, sklearn_p, atol=1e-9), "JSON formula mismatch"
    (out_dir / "model.json").write_text(json.dumps(model, indent=2) + "\n")
    print(f"Wrote {out_dir / 'model.json'}  example p = "
          f"{model['example']['probability']:.6f}")
    write_model_card_starter(out_dir / "MODEL-CARD.md", model)
    print(f"Wrote {out_dir / 'MODEL-CARD.md'}")


def write_model_card_starter(path: Path, m: dict) -> None:
    met, base, gbm = m["metrics"], m["baselines"], m["gbm_comparison"]
    main_only, calib, fair, tri = (m["main_effects_only_logistic"],
                                   m["calibration_oof"], m["fairness_oof"],
                                   m["triage_top_decile_oof"])
    pct, hold, sens = (m["score_percentiles_oof"], m["holdout"],
                       m["sensitivity_target_eq4"])
    coef_rows = "\n".join(f"| `{k}` | {v:+.4f} |"
                          for k, v in m["coefficients"].items())
    inter_rows = "\n".join(f"| `{k}` | {v:+.4f} |"
                           for k, v in m["interactions"].items())
    num_rows = "\n".join(
        f"| `{k}` | {v['mean']:.4f} | {v['std']:.4f} | {v['coef']:+.4f} |"
        for k, v in m["numeric_terms"].items())
    calib_rows = "\n".join(
        f"| {b['n']:,} | {b['mean_pred']:.3f} | {b['observed']:.3f} |"
        for b in calib["bins"])
    fair_rows = ""
    for group, rows in fair.items():
        for level, r in rows.items():
            fair_rows += (f"| {group} | {level} | {r['n']:,} | "
                          f"{r['prevalence']:.3f} | {r['mean_score']:.3f} | "
                          f"{_fmt(r['auc'], 3)} | {r['brier']:.4f} |\n")
    form_rows = "\n".join(
        f"| `{f['name']}` | {f['type']} | "
        f"{', '.join(map(str, f.get('values', []))) or f.get('notes', '')} |"
        for f in m["form_fields"])
    path.write_text(f"""# Model Card — Second Look overlooked-risk model v{m['version']}

## What it predicts

`{m['target']}` — {m['target_definition']}. The product uses it as an
*Overlooked score* (`round(100 × p)`) to decide which animals to lift
into sponsorship campaigns first: a triage aid for giving animals
**more** attention, never less care.

Trained {m['trained_date']} on the official PetFinder Adoption
Prediction starter data (train.csv, {met['n_train']:,} labelled
profiles). Competition context (official, verified after joining as
solo participant, 327 teams at join): PetFinder.my AI Fur
Good, total prize US$100,000, writeup max 2,500 words (max 5 writeups
per team), final deadline 28 Feb 2027 23:59 UTC.

## Data and target

- AdoptionSpeed distribution: {m['data']['adoption_speed_distribution']}
  (0 same day, 1 = 1-7d, 2 = 8-30d, 3 = 31-90d, 4 = not adopted after
  100d). Label `long_stay = AdoptionSpeed >= 3` = not adopted within
  30 days; prevalence **{met['prevalence_long_stay']:.3f}**.
- Sensitivity: with the stricter target AdoptionSpeed == 4
  (prevalence {sens['prevalence']:.3f}) the same model reaches CV AUC
  {sens['auc_mean']:.4f} — the very slowest animals are easier to spot.
- Not features: PetID, RescuerID, Name, State (StateLabels.csv not
  available; State used only for group analysis in the notebook),
  and intake_type, which does not exist in the starter data.
- Colour mapping uses the competition codebook (1 Black, 2 Brown =
  dark; 3 Golden, 4 Yellow, 5 Cream, 7 White = light; 6 Gray = mixed;
  two colours dark+light = mixed). **ColorLabels.csv was not available
  in the workspace**, so this mapping awaits label-file verification.
- Breed names come from the official BreedLabels.csv (307 breeds);
  breed identity itself is not a model feature, only mixed_breed
  (Breed2 != 0 or Breed1 = Mixed Breed).
- All features are known at listing time; no outcome leakage. Photo
  count, video, fee and description length are listing-effort signals
  a shelter controls — the model partly scores profile quality, which
  the product should present as actionable advice, not fate.

## Form fields (exact)

| Field | Type | Values / notes |
|---|---|---|
{form_rows}

Reference levels (coefficient 0): dog, small, neutered_male, dark
coat, health_needs 0, purebred, short fur, vaccinated yes, dewormed
yes, age bin 1to2y.

## Model choice

Regularised logistic regression (C=1.0, numeric scaler inside the CV
pipeline) plus explicit interaction/age-bin terms, all computable
exactly in the browser. Main-effects-only logistic CV AUC
{main_only['auc_mean']:.4f}; HistGradientBoosting on base fields
{gbm['auc_mean']:.4f}; shipped logistic + interactions
{met['cv_auc_mean']:.4f} — within {gbm['auc_mean'] - met['cv_auc_mean']:.4f}
AUC of the GBM, so no tree ensemble ships and per-factor explanations
stay exact. (The earlier Austin-trained v1 model, now a transfer
appendix, reached CV AUC 0.7265 on its own >30-day shelter-stay
target; targets and populations differ, so AUCs are not comparable.)

## Metrics (5-fold stratified CV, seed {SEED}; holdout 20% stratified)

| Model | AUC | Log-loss | Brier |
|---|---|---|---|
| Majority baseline | 0.5000 | {base['majority']['logloss']:.4f} | {base['majority']['brier']:.4f} |
| Age + species rule | {base['age_species_rule']['auc_mean']:.4f} ± {base['age_species_rule']['auc_std']:.4f} | {base['age_species_rule']['logloss_mean']:.4f} | {base['age_species_rule']['brier_mean']:.4f} |
| Logistic, main effects only | {main_only['auc_mean']:.4f} ± {main_only['auc_std']:.4f} | {main_only['logloss_mean']:.4f} | {main_only['brier_mean']:.4f} |
| **Logistic + interactions (shipped)** | **{met['cv_auc_mean']:.4f} ± {met['cv_auc_std']:.4f}** | **{met['cv_logloss_mean']:.4f}** | **{met['cv_brier_mean']:.4f}** |
| HistGradientBoosting (base fields) | {gbm['auc_mean']:.4f} ± {gbm['auc_std']:.4f} | {gbm['logloss_mean']:.4f} | {gbm['brier_mean']:.4f} |

Holdout (n={hold['n_test']:,}): logistic AUC {hold['logistic']['auc']:.4f},
log-loss {hold['logistic']['logloss']:.4f}; GBM AUC
{hold['hist_gbm']['auc']:.4f}, log-loss {hold['hist_gbm']['logloss']:.4f}.
No temporal split is possible (starter data has no listing dates);
the stratified holdout + CV are the honest substitutes, stated as such.

Triage view (out-of-fold): top-scored decile precision
{tri['top_decile_precision']:.1%}, recall {tri['top_decile_recall']:.1%}
of all long stays ({tri['lift_vs_prevalence']:.2f}× base rate).
Score percentiles (out-of-fold): median {pct['p50']:.0f},
p75 {pct['p75']:.0f}, p90 {pct['p90']:.0f}, p95 {pct['p95']:.0f},
p99 {pct['p99']:.0f}.

## Calibration (out-of-fold)

ECE {calib['ece']:.4f}; slope {calib['slope']:.3f}, intercept
{calib['intercept']:+.3f} (ideal 1 / 0).

| Bin n | Mean predicted | Observed rate |
|---|---|---|
{calib_rows}

## Fairness / error analysis (out-of-fold)

| Grouping | Level | n | Prevalence | Mean score | AUC | Brier |
|---|---|---|---|---|---|---|
{fair_rows}
## Coefficients

Intercept {m['intercept']:+.4f}. Numeric terms (log1p, standardised):

| Term | Mean | Std | Coefficient |
|---|---|---|---|
{num_rows}

| Base dummy | Coefficient |
|---|---|
{coef_rows}

| Interaction / age-bin term | Coefficient |
|---|---|
{inter_rows}

## Using model.json in the browser (exact formula)

Derived dummies: `no_photo = photo_amt==0`, `has_video = video_amt>0`,
`fee_free = fee==0`, `litter = quantity>1`,
`desc_short = description_words<10`. Age bins in months
`[0,2,6,12,24,60,∞)` → `lt2mo, 2to6mo, 6to12mo, 1to2y (reference),
2to5y, 5yplus`. `age_c = log1p(age_months) - log1p(12)`.

```js
function buildFeatures(inp) {{
  const f = {{}};
  const cat = inp.species === 'cat' ? 1 : 0;
  const age_c = Math.log1p(Math.min(inp.age_months, 240)) - Math.log1p(12);
  f.age_months_log1p = Math.log1p(Math.min(inp.age_months, 240));
  f.fee_log1p = Math.log1p(Math.max(inp.fee, 0));
  f.quantity_log1p = Math.log1p(Math.max(inp.quantity, 1));
  f.photo_amt_log1p = Math.log1p(Math.max(inp.photo_amt, 0));
  f.description_words_log1p = Math.log1p(Math.max(inp.description_words, 0));
  f.species_cat = cat;
  f.size_medium = inp.size === 'medium' ? 1 : 0;
  f.size_large = inp.size === 'large' ? 1 : 0;
  for (const s of ['spayed_female','intact_male','intact_female','unknown'])
    f['sex_' + s] = inp.sex_neutered === s ? 1 : 0;
  f.coat_light = inp.coat === 'light' ? 1 : 0;
  f.coat_mixed = inp.coat === 'mixed' ? 1 : 0;
  f.health_needs_1 = inp.health_needs === 1 ? 1 : 0;
  f.health_needs_2 = inp.health_needs === 2 ? 1 : 0;
  f.mixed_breed = inp.mixed_breed ? 1 : 0;
  f.fur_medium = inp.fur_length === 'medium' ? 1 : 0;
  f.fur_long = inp.fur_length === 'long' ? 1 : 0;
  for (const n of ['vaccinated','dewormed']) {{
    f[n + '_no'] = inp[n] === 'no' ? 1 : 0;
    f[n + '_not_sure'] = inp[n] === 'not_sure' ? 1 : 0;
  }}
  f.no_photo = inp.photo_amt === 0 ? 1 : 0;
  f.has_video = inp.video_amt > 0 ? 1 : 0;
  f.fee_free = inp.fee === 0 ? 1 : 0;
  f.litter = inp.quantity > 1 ? 1 : 0;
  f.desc_short = inp.description_words < 10 ? 1 : 0;
  f.cat_x_medium = cat * f.size_medium;
  f.cat_x_large = cat * f.size_large;
  f.cat_x_age = cat * age_c;
  f.medium_x_age = f.size_medium * age_c;
  f.large_x_age = f.size_large * age_c;
  f.cat_x_health_needs_1 = cat * f.health_needs_1;
  f.cat_x_health_needs_2 = cat * f.health_needs_2;
  for (const s of ['spayed_female','intact_male','intact_female','unknown'])
    f['cat_x_' + s] = cat * f['sex_' + s];
  const edges = [2, 6, 12, 24, 60];
  const labels = ['lt2mo','2to6mo','6to12mo','1to2y','2to5y','5yplus'];
  let bin = '5yplus';
  for (let i = 0; i < edges.length; i++)
    if (inp.age_months < edges[i]) {{ bin = labels[i]; break; }}
  if (bin !== '1to2y') {{
    f['agebin_' + bin] = 1;
    f['cat_x_agebin_' + bin] = cat;
  }}
  f.cat_x_no_photo = cat * f.no_photo;
  f.cat_x_vaccinated_no = cat * f.vaccinated_no;
  f.cat_x_fur_long = cat * f.fur_long;
  f.cat_x_mixed_breed = cat * f.mixed_breed;
  f.young_x_no_photo = (inp.age_months < 6 ? 1 : 0) * f.no_photo;
  return f;
}}

function predict(model, input) {{
  const f = buildFeatures(input);
  let z = model.intercept;
  for (const [k, t] of Object.entries(model.numeric_terms))
    z += t.coef * ((f[k] - t.mean) / t.std);
  for (const [k, v] of Object.entries(model.coefficients)) z += v * (f[k] || 0);
  for (const [k, v] of Object.entries(model.interactions)) z += v * (f[k] || 0);
  const p = 1 / (1 + Math.exp(-z));
  return {{ probability: p, score: Math.round(100 * p) }};
}}
```

Cross-check: input `{json.dumps(m['example']['input'])}` must give
p = {m['example']['probability']:.6f} (score
{round(100 * m['example']['probability'])}), stored in `model.json`
under `example`.

## Limitations

- Starter data is historical PetFinder.my listings (2019-era
  competition data); current shelter conditions may differ.
- Colour-code mapping awaits ColorLabels.csv verification; State has
  no labels and is not a feature.
- AdoptionSpeed is a binned outcome; >=3 mixes 31-90 days with
  never-adopted. The ==4 sensitivity is reported above.
- Listing-effort features (photos, description) mean the score partly
  reflects profile quality; present it as actionable, not destiny.
- No dates in starter data: no temporal validation possible.
- AUC ≈ {met['cv_auc_mean']:.2f} is triage, not a verdict on an
  individual animal.

## Retraining

```bash
python train_model.py --starter-csv data/train.csv \\
    --breed-labels data/BreedLabels.csv
python train_model.py --austin   # v1 Austin transfer-appendix model
```
""")



def cli() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--starter-csv", type=Path,
                    default=Path.home() / "workspace/kaggle/data/train.csv",
                    help="official PetFinder Adoption Prediction train.csv "
                         "(primary model)")
    ap.add_argument("--breed-labels", type=Path,
                    default=Path.home() / "workspace/kaggle/data/BreedLabels.csv")
    ap.add_argument("--austin", action="store_true",
                    help="train the v1 Austin transfer-appendix model instead")
    ap.add_argument("--out-dir", type=Path, default=HERE)
    ap.add_argument("--force-download", action="store_true",
                    help="Austin mode: refresh the cached CSVs")
    args = ap.parse_args()
    if args.austin:
        main_austin(args)
    else:
        main_starter(args)


if __name__ == "__main__":
    cli()
