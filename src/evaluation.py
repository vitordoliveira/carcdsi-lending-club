"""Métricas de avaliação e geração de gráficos científicos para análise de risco de crédito."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import ks_2samp
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_ks_statistic(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Calcula a estatística Kolmogorov-Smirnov (KS) entre bons e maus pagadores."""
    probs_pos = y_prob[y_true == 1]
    probs_neg = y_prob[y_true == 0]
    ks_stat, _ = ks_2samp(probs_pos, probs_neg)
    return float(ks_stat)


def find_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Encontra o limiar de decisão que maximiza o F1-Score na validação."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    f1s = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
) -> dict:
    """Calcula o conjunto completo de métricas prometido no Entregável 2."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob)), 4),
        "log_loss": round(float(log_loss(y_true, np.clip(y_prob, 1e-6, 1 - 1e-6))), 4),
        "ks_statistic": round(compute_ks_statistic(y_true, y_prob), 4),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def plot_class_distribution(y: pd.Series, output_path: Path) -> None:
    """Plota a distribuição das classes Fully Paid vs Charged Off."""
    sns.set_theme(style="whitegrid")
    counts = y.value_counts().sort_index()
    labels = ["Fully Paid (0)", "Charged Off (1)"]
    values = [int(counts.get(0, 0)), int(counts.get(1, 0))]
    pcts = [v / sum(values) * 100 for v in values]

    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    bars = ax.bar(labels, values, color=["#2b5c8f", "#c0392b"], width=0.52)
    for bar, val, pct in zip(bars, values, pcts):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(values) * 0.02,
            f"{val:,}\n({pct:.2f}%)".replace(",", "."),
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylabel("Número de Empréstimos")
    ax.set_title("Distribuição da Variável-Alvo (loan_status)")
    ax.set_ylim(0, max(values) * 1.18)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_roc_and_pr_curves(
    y_test: np.ndarray,
    probs_by_model: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Gera figura lado a lado com curvas ROC e Precision-Recall de todos os modelos."""
    sns.set_theme(style="whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8))
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for (name, y_prob), color in zip(probs_by_model.items(), colors):
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = roc_auc_score(y_test, y_prob)
        ax1.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.4f})", color=color, linewidth=2)

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = average_precision_score(y_test, y_prob)
        ax2.plot(rec, prec, label=f"{name} (PR-AUC = {pr_auc:.4f})", color=color, linewidth=2)

    ax1.plot([0, 1], [0, 1], "k--", alpha=0.5, label="Aleatório (AUC = 0.50)")
    ax1.set_title("Curva ROC — Conjunto de Teste")
    ax1.set_xlabel("Taxa de Falsos Positivos (FPR)")
    ax1.set_ylabel("Taxa de Verdadeiros Positivos (TPR / Recall)")
    ax1.legend(loc="lower right", fontsize=8.5)

    baseline_pr = float(y_test.mean())
    ax2.axhline(baseline_pr, color="k", linestyle="--", alpha=0.5, label=f"Baseline ({baseline_pr:.4f})")
    ax2.set_title("Curva Precision-Recall — Conjunto de Teste")
    ax2.set_xlabel("Recall (Sensibilidade)")
    ax2.set_ylabel("Precisão (Precision)")
    ax2.legend(loc="upper right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_confusion_matrices(
    metrics_by_model: Dict[str, dict],
    output_path: Path,
) -> None:
    """Gera grade 2x2 com a Matriz de Confusão de cada modelo no conjunto de teste."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes_flat = axes.flatten()

    for ax, (name, m) in zip(axes_flat, metrics_by_model.items()):
        cm_dict = m["confusion_matrix"]
        mat = np.array([[cm_dict["tn"], cm_dict["fp"]], [cm_dict["fn"], cm_dict["tp"]]])
        sns.heatmap(
            mat,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Prev: Fully Paid", "Prev: Charged Off"],
            yticklabels=["Real: Fully Paid", "Real: Charged Off"],
        )
        ax.set_title(f"{name} (threshold={m['threshold']:.2f})")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)


def plot_model_comparison(metrics_df: pd.DataFrame, output_path: Path) -> None:
    """Plota gráfico comparativo de barras das principais métricas por modelo."""
    sns.set_theme(style="whitegrid")
    plot_cols = ["roc_auc", "pr_auc", "f1_score", "recall", "ks_statistic"]
    melted = metrics_df.melt(
        id_vars="model",
        value_vars=plot_cols,
        var_name="Métrica",
        value_name="Valor",
    )
    label_map = {
        "roc_auc": "ROC-AUC",
        "pr_auc": "PR-AUC",
        "f1_score": "F1-Score",
        "recall": "Recall",
        "ks_statistic": "KS",
    }
    melted["Métrica"] = melted["Métrica"].map(label_map)

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    sns.barplot(data=melted, x="Métrica", y="Valor", hue="model", ax=ax, palette="Set2")
    ax.set_ylim(0, 1.0)
    ax.set_title("Comparativo de Desempenho dos Modelos no Conjunto de Teste")
    ax.set_ylabel("Pontuação")
    ax.legend(title="Modelo", loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(output_path, dpi=300)
    plt.close(fig)
