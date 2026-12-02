"""Explicabilidade global e local com SHAP para o modelo campeão."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


FEATURE_LABELS_PT = {
    "loan_amnt": "Valor do empréstimo",
    "term_months": "Prazo (meses)",
    "int_rate_num": "Taxa de juros (%)",
    "installment": "Valor da parcela mensal",
    "annual_inc": "Renda anual",
    "dti": "Razão dívida/renda (DTI)",
    "emp_length_years": "Tempo de emprego (anos)",
    "delinq_2yrs": "Atrasos nos últimos 2 anos",
    "inq_last_6mths": "Consultas de crédito (6 meses)",
    "open_acc": "Contas de crédito abertas",
    "pub_rec": "Registros públicos negativos",
    "revol_bal": "Saldo rotativo",
    "revol_util_num": "Utilização de crédito rotativo (%)",
    "total_acc": "Total de contas de crédito",
    "pub_rec_bankruptcies": "Falências registradas",
    "credit_history_years": "Tempo de histórico de crédito (anos)",
    "grade_num": "Classificação de risco (Grade)",
    "sub_grade_num": "Sub-classificação de risco (Sub-grade)",
    "loan_to_income": "Razão empréstimo/renda anual",
    "installment_to_monthly_inc": "Comprometimento da renda mensal",
    "open_acc_ratio": "Proporção de contas ativas",
}


def _humanize_feature(name: str) -> str:
    if name in FEATURE_LABELS_PT:
        return FEATURE_LABELS_PT[name]
    if name.startswith("purpose_"):
        return f"Finalidade: {name.replace('purpose_', '')}"
    if name.startswith("home_ownership_"):
        return f"Moradia: {name.replace('home_ownership_', '')}"
    if name.startswith("verification_status_"):
        return f"Verificação de renda: {name.replace('verification_status_', '')}"
    return name


def compute_shap_values(
    pipeline: Pipeline,
    X_background: pd.DataFrame,
    X_explain: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Calcula valores SHAP para a classe positiva (Charged Off) do pipeline treinado."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_bg_t = preprocessor.transform(X_background)
    X_exp_t = preprocessor.transform(X_explain)
    feature_names = list(preprocessor.get_feature_names_out())

    cls_name = type(classifier).__name__
    if cls_name in {"XGBClassifier", "RandomForestClassifier", "DecisionTreeClassifier"}:
        explainer = shap.TreeExplainer(classifier)
        shap_vals = explainer.shap_values(X_exp_t)
        if isinstance(shap_vals, list):
            shap_pos = np.asarray(shap_vals[1])
        elif shap_vals.ndim == 3:
            shap_pos = shap_vals[:, :, 1]
        else:
            shap_pos = np.asarray(shap_vals)
    else:
        explainer = shap.LinearExplainer(classifier, X_bg_t)
        shap_pos = np.asarray(explainer.shap_values(X_exp_t))

    return shap_pos, X_exp_t, feature_names


def plot_shap_summary(
    shap_values: np.ndarray,
    X_transformed: np.ndarray,
    feature_names: List[str],
    output_path: Path,
    max_display: int = 12,
) -> List[Dict[str, float]]:
    """Salva o gráfico de importância global SHAP e retorna o ranking das top features."""
    mean_abs = np.abs(shap_values).mean(axis=0)
    top_idx = np.argsort(mean_abs)[::-1][:max_display]

    top_features = [
        {
            "feature": feature_names[i],
            "label_pt": _humanize_feature(feature_names[i]),
            "mean_abs_shap": round(float(mean_abs[i]), 4),
        }
        for i in top_idx
    ]

    display_names = [_humanize_feature(f) for f in feature_names]
    plt.figure(figsize=(9.5, 5.5))
    shap.summary_plot(
        shap_values,
        X_transformed,
        feature_names=display_names,
        max_display=max_display,
        show=False,
    )
    plt.title("Importância Global das Variáveis (SHAP — Classe Charged Off)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()

    return top_features


def extract_local_factors(
    shap_row: np.ndarray,
    feature_names: List[str],
    top_k: int = 5,
) -> List[Dict[str, object]]:
    """Extrai os top_k fatores locais mais influentes para um único solicitante."""
    idx = np.argsort(np.abs(shap_row))[::-1][:top_k]
    factors = []
    for i in idx:
        val = float(shap_row[i])
        factors.append(
            {
                "feature": feature_names[i],
                "label_pt": _humanize_feature(feature_names[i]),
                "shap_value": round(val, 4),
                "direction": "aumenta o risco" if val > 0 else "reduz o risco",
            }
        )
    return factors
