"""Pré-processamento do Lending Club Dataset com prevenção de data leakage."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATASET_URL = (
    "https://raw.githubusercontent.com/akshayr89/"
    "Lending-Club---Exploratory-Data-Analysis/master/loan.csv"
)

NUMERIC_FEATURES = [
    "loan_amnt",
    "term_months",
    "int_rate_num",
    "installment",
    "annual_inc",
    "dti",
    "emp_length_years",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util_num",
    "total_acc",
    "pub_rec_bankruptcies",
    "credit_history_years",
    "grade_num",
    "sub_grade_num",
    "loan_to_income",
    "installment_to_monthly_inc",
    "open_acc_ratio",
]

CATEGORICAL_FEATURES = [
    "home_ownership",
    "verification_status",
    "purpose",
]

LEAKAGE_COLUMNS = [
    "funded_amnt",
    "funded_amnt_inv",
    "out_prncp",
    "out_prncp_inv",
    "total_pymnt",
    "total_pymnt_inv",
    "total_rec_prncp",
    "total_rec_int",
    "total_rec_late_fee",
    "recoveries",
    "collection_recovery_fee",
    "last_pymnt_d",
    "last_pymnt_amnt",
    "last_credit_pull_d",
]


def ensure_dataset(data_path: Path) -> Path:
    """Garante que o arquivo CSV do Lending Club esteja disponível localmente."""
    if data_path.exists() and data_path.stat().st_size > 1_000_000:
        return data_path

    data_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Baixando Lending Club Dataset para {data_path}...")
    resp = requests.get(DATASET_URL, timeout=60)
    resp.raise_for_status()
    data_path.write_bytes(resp.content)
    return data_path


def _parse_percent(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace("%", "", regex=False).str.strip(),
        errors="coerce",
    )


def _parse_term(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.extract(r"(\d+)")[0],
        errors="coerce",
    )


def _parse_emp_length(val: object) -> float:
    if pd.isna(val):
        return np.nan
    s = str(val).strip()
    if "< 1" in s:
        return 0.0
    match = re.search(r"(\d+)", s)
    return float(match.group(1)) if match else np.nan


def _parse_grade(val: object) -> float:
    mapping = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6, "G": 7}
    return float(mapping.get(str(val).strip(), np.nan))


def _parse_sub_grade(val: object) -> float:
    s = str(val).strip()
    if len(s) == 2 and s[0] in "ABCDEFG" and s[1].isdigit():
        letter_idx = ord(s[0]) - ord("A")
        num_idx = int(s[1])
        return float(letter_idx * 5 + num_idx)
    return np.nan


def _parse_mon_yy(series: pd.Series) -> pd.Series:
    """Converte strings no formato 'Dec-11' / 'Jan-85' para datetime."""
    dt = pd.to_datetime(series, format="%b-%y", errors="coerce")
    # Corrige datas interpretadas no futuro (ex.: '68' -> 2068 em vez de 1968)
    mask_future = dt.dt.year > 2020
    dt = dt.where(~mask_future, dt - pd.DateOffset(years=100))
    return dt


def load_and_prepare_dataframe(data_path: Path) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """Carrega o Lending Club Dataset, filtra o target e aplica engenharia de atributos."""
    ensure_dataset(data_path)
    raw = pd.read_csv(data_path, low_memory=False)
    total_raw_rows = len(raw)
    total_raw_cols = raw.shape[1]

    # Filtra apenas desfechos consolidados (remove 'Current')
    df = raw[raw["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    y = (df["loan_status"] == "Charged Off").astype(int)

    # Remove explicitamente colunas de vazamento pós-concessão (data leakage)
    leakage_present = [c for c in LEAKAGE_COLUMNS if c in df.columns]
    df.drop(columns=leakage_present, inplace=True, errors="ignore")

    # Conversões e engenharia de atributos pré-concessão
    df["term_months"] = _parse_term(df["term"])
    df["int_rate_num"] = _parse_percent(df["int_rate"])
    df["revol_util_num"] = _parse_percent(df["revol_util"])
    df["emp_length_years"] = df["emp_length"].apply(_parse_emp_length)
    df["grade_num"] = df["grade"].apply(_parse_grade)
    df["sub_grade_num"] = df["sub_grade"].apply(_parse_sub_grade)

    issue_dt = _parse_mon_yy(df["issue_d"])
    earliest_dt = _parse_mon_yy(df["earliest_cr_line"])
    df["credit_history_years"] = ((issue_dt - earliest_dt).dt.days / 365.25).clip(lower=0)

    # Razões financeiras derivadas
    df["loan_to_income"] = df["loan_amnt"] / (df["annual_inc"].clip(lower=1.0))
    df["installment_to_monthly_inc"] = df["installment"] / (
        (df["annual_inc"].clip(lower=1.0)) / 12.0
    )
    df["open_acc_ratio"] = df["open_acc"] / (df["total_acc"].clip(lower=1.0))

    # Agrupa categorias muito raras em home_ownership
    df["home_ownership"] = df["home_ownership"].replace({"NONE": "OTHER", "ANY": "OTHER"})

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()

    stats = {
        "total_raw_rows": int(total_raw_rows),
        "total_raw_cols": int(total_raw_cols),
        "filtered_rows": int(len(df)),
        "removed_current_rows": int(total_raw_rows - len(df)),
        "fully_paid_count": int((y == 0).sum()),
        "charged_off_count": int((y == 1).sum()),
        "default_rate": float(y.mean()),
        "leakage_columns_removed": leakage_present,
        "selected_numeric_features": len(NUMERIC_FEATURES),
        "selected_categorical_features": len(CATEGORICAL_FEATURES),
    }
    return X, y, stats


def build_preprocessor(scale_numeric: bool = True) -> ColumnTransformer:
    """Constrói o ColumnTransformer para imputação, padronização e codificação."""
    num_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ]

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(num_steps), NUMERIC_FEATURES),
            ("cat", Pipeline(cat_steps), CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )
