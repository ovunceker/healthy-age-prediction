"""
Shared data loading + cleaning for the ECG age-prediction project.

Everyone on the team should import from here rather than writing their own
cleaning logic, so all models are trained/evaluated on an identical cohort.

Usage:
    from data.load_data import load_clean_subject_info

    info = load_clean_subject_info()
"""

import pandas as pd


def load_clean_subject_info(csv_path: str = "data/raw/subject-info.csv") -> pd.DataFrame:
    """
    Load subject-info.csv and apply the team's agreed cleaning rules.

    Cleaning rules (documented so everyone knows what's applied):
      1. Drop subject 335 entirely — missing age, sex, AND BMI (no usable metadata).
      2. Flag subjects with missing Age_group — kept in the dataframe (they still
         have usable Sex/BMI), but callers doing age-related work should filter
         them out explicitly via the `has_age` column this function adds.

    Returns
    -------
    pd.DataFrame with an added boolean column `has_age`, so age-based code can do:
        info_for_age_task = info[info['has_age']]
    while sex/BMI-based code can just use `info` directly.
    """
    info = pd.read_csv(csv_path)

    # Rule 1: drop subjects with no usable metadata at all
    info = info[info["ID"] != 335].copy()

    # Rule 2: flag (don't drop) subjects missing age group
    info["has_age"] = info["Age_group"].notna()

    return info


def summarize_cohort(info: pd.DataFrame) -> pd.DataFrame:
    """
    Build the cohort summary table: counts / demographics by age group.
    Only includes subjects with a valid Age_group (has_age == True).
    """
    age_valid = info[info["has_age"]]
    summary = age_valid.groupby("Age_group").agg(
        n_subjects=("ID", "count"),
        pct_female=("Sex", "mean"),
        mean_BMI=("BMI", "mean"),
        pct_device_1=("Device", "mean"),
    ).reset_index()
    return summary


if __name__ == "__main__":
    # Quick manual check when run directly: python3 data/load_data.py
    info = load_clean_subject_info()
    print(f"Total subjects after cleaning: {len(info)}")
    print(f"Subjects missing age group: {(~info['has_age']).sum()}")
    print(info["BMI"].describe())
    print()

    cohort_summary = summarize_cohort(info)
    print(cohort_summary)

    info.to_csv("data/cleaned_subject_info.csv", index=False)
    cohort_summary.to_csv("data/cohort_summary.csv", index=False)
    print("\nSaved: data/cleaned_subject_info.csv and data/cohort_summary.csv")
