"""Pipeline completo do Projeto Final CARCDSI — Risco de Crédito (ML + SHAP + LLM).

Autores:
    - David Rocha Alves (CG3034356)
    - Vitor de Oliveira Rodrigues (CG3028704)
Disciplina: Ciência de Dados e Sistemas Inteligentes (CARCDSI) — IFSP Caraguatatuba
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

from src.evaluation import (
    evaluate_predictions,
    find_best_f1_threshold,
    plot_class_distribution,
    plot_confusion_matrices,
    plot_model_comparison,
    plot_roc_and_pr_curves,
)
from src.explainability import compute_shap_values, extract_local_factors, plot_shap_summary
from src.llm_explainer import LocalCreditLLMExplainer, classify_risk_tier
from src.models import build_models
from src.preprocessing import load_and_prepare_dataframe

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "loan.csv"
RESULTS_DIR = BASE_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "models"


def run_pipeline() -> None:
    t0 = time.time()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("1. CARREGAMENTO E PRÉ-PROCESSAMENTO (Lending Club Dataset)")
    print("=" * 72)
    X, y, dataset_stats = load_and_prepare_dataframe(DATA_PATH)
    print(f"Registros brutos: {dataset_stats['total_raw_rows']:,} | Colunas: {dataset_stats['total_raw_cols']}")
    print(f"Registros consolidados (Fully Paid + Charged Off): {dataset_stats['filtered_rows']:,}")
    print(
        f"Fully Paid: {dataset_stats['fully_paid_count']:,} | "
        f"Charged Off: {dataset_stats['charged_off_count']:,} "
        f"({dataset_stats['default_rate'] * 100:.2f}%)"
    )

    plot_class_distribution(y, FIGURES_DIR / "class_distribution.png")

    # Divisão estratificada: 70% treino, 15% validação (ajuste de threshold), 15% teste final
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.1765, stratify=y_train_val, random_state=42
    )

    neg_count = int((y_train == 0).sum())
    pos_count = int((y_train == 1).sum())
    scale_pos_weight = neg_count / max(pos_count, 1)
    print(
        f"Split estratificado -> Treino: {len(X_train):,} | "
        f"Validação: {len(X_val):,} | Teste: {len(X_test):,} | "
        f"scale_pos_weight={scale_pos_weight:.2f}"
    )

    print("\n" + "=" * 72)
    print("2. VALIDAÇÃO CRUZADA (5-Fold StratifiedKFold) E TREINAMENTO DOS 4 MODELOS")
    print("=" * 72)
    models = build_models(scale_pos_weight=scale_pos_weight, random_state=42)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    cv_results = {}
    test_metrics = {}
    test_probs = {}
    trained_models = {}

    for name, pipeline in models.items():
        print(f"\n>>> Avaliando {name}...")
        t_m = time.time()
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=-1,
        )
        cv_results[name] = {
            "cv_roc_auc_mean": round(float(scores["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(scores["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(scores["test_pr_auc"].mean()), 4),
            "cv_pr_auc_std": round(float(scores["test_pr_auc"].std()), 4),
        }

        # Treina no treino e ajusta threshold ótimo de F1 na validação
        pipeline.fit(X_train, y_train)
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        best_thr, best_val_f1 = find_best_f1_threshold(y_val.to_numpy(), val_prob)

        # Reajusta no treino+validação e avalia no conjunto de teste cego
        pipeline.fit(X_train_val, y_train_val)
        test_prob = pipeline.predict_proba(X_test)[:, 1]
        metrics = evaluate_predictions(y_test.to_numpy(), test_prob, threshold=best_thr)
        metrics["val_best_f1"] = round(best_val_f1, 4)
        metrics["cv_roc_auc_mean"] = cv_results[name]["cv_roc_auc_mean"]
        metrics["cv_pr_auc_mean"] = cv_results[name]["cv_pr_auc_mean"]
        metrics["train_time_sec"] = round(time.time() - t_m, 2)

        test_metrics[name] = metrics
        test_probs[name] = test_prob
        trained_models[name] = pipeline

        print(
            f"    ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} | "
            f"F1={metrics['f1_score']:.4f} | Recall={metrics['recall']:.4f} | "
            f"Precision={metrics['precision']:.4f} | KS={metrics['ks_statistic']:.4f} | "
            f"Acc={metrics['accuracy']:.4f} | LogLoss={metrics['log_loss']:.4f}"
        )

    # Seleciona modelo campeão por PR-AUC (com desempate por ROC-AUC)
    champion_name = max(
        test_metrics.keys(),
        key=lambda k: (test_metrics[k]["pr_auc"], test_metrics[k]["roc_auc"]),
    )
    champion_model = trained_models[champion_name]
    champion_threshold = test_metrics[champion_name]["threshold"]
    print(f"\n>>> MODELO CAMPEÃO SELECIONADO: {champion_name} (PR-AUC={test_metrics[champion_name]['pr_auc']:.4f})")

    joblib.dump(
        {"model_name": champion_name, "pipeline": champion_model, "threshold": champion_threshold},
        MODELS_DIR / "champion_model.joblib",
    )

    # Tabela consolidada e gráficos comparativos
    rows = []
    for name, m in test_metrics.items():
        rows.append(
            {
                "model": name,
                "cv_roc_auc": m["cv_roc_auc_mean"],
                "cv_pr_auc": m["cv_pr_auc_mean"],
                "roc_auc": m["roc_auc"],
                "pr_auc": m["pr_auc"],
                "f1_score": m["f1_score"],
                "recall": m["recall"],
                "precision": m["precision"],
                "accuracy": m["accuracy"],
                "ks_statistic": m["ks_statistic"],
                "log_loss": m["log_loss"],
                "threshold": m["threshold"],
            }
        )
    metrics_df = pd.DataFrame(rows)
    metrics_df.to_csv(RESULTS_DIR / "metrics_table.csv", index=False)

    plot_roc_and_pr_curves(y_test.to_numpy(), test_probs, FIGURES_DIR / "roc_pr_curves.png")
    plot_confusion_matrices(test_metrics, FIGURES_DIR / "confusion_matrices.png")
    plot_model_comparison(metrics_df, FIGURES_DIR / "model_comparison.png")

    print("\n" + "=" * 72)
    print(f"3. EXPLICABILIDADE SHAP ({champion_name})")
    print("=" * 72)
    X_bg = X_train_val.sample(n=min(500, len(X_train_val)), random_state=42)
    X_shap_sample = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    shap_vals, X_shap_t, feature_names = compute_shap_values(champion_model, X_bg, X_shap_sample)
    top_global_features = plot_shap_summary(
        shap_vals, X_shap_t, feature_names, FIGURES_DIR / "shap_summary.png", max_display=12
    )
    print("Top 5 variáveis globais (SHAP):")
    for f in top_global_features[:5]:
        print(f"  - {f['label_pt']} ({f['feature']}): |SHAP| médio = {f['mean_abs_shap']:.4f}")

    print("\n" + "=" * 72)
    print("4. INTEGRAÇÃO COM LLM LOCAL (Hugging Face Transformers — Qwen2.5-0.5B-Instruct)")
    print("=" * 72)
    sample_probs = champion_model.predict_proba(X_shap_sample)[:, 1]
    order = np.argsort(sample_probs)
    picked_positions = [
        ("Baixo Risco", int(order[int(len(order) * 0.08)])),
        ("Risco Moderado", int(order[int(len(order) * 0.55)])),
        ("Alto Risco", int(order[int(len(order) * 0.96)])),
    ]

    llm = LocalCreditLLMExplainer()
    llm_cases = []
    for case_label, pos in picked_positions:
        row_df = X_shap_sample.iloc[pos]
        prob = float(sample_probs[pos])
        local_factors = extract_local_factors(shap_vals[pos], feature_names, top_k=5)
        applicant_dict = {
            "loan_amnt": float(row_df["loan_amnt"]),
            "term_months": float(row_df["term_months"]),
            "int_rate_num": float(row_df["int_rate_num"]),
            "annual_inc": float(row_df["annual_inc"]),
            "dti": float(row_df["dti"]),
            "purpose": str(row_df["purpose"]),
            "grade_num": float(row_df["grade_num"]),
        }
        explanation = llm.generate_explanation(
            applicant=applicant_dict,
            default_prob=prob,
            threshold=champion_threshold,
            local_factors=local_factors,
        )
        case_record = {
            "profile_case": case_label,
            "risk_tier": classify_risk_tier(prob),
            "default_probability": round(prob, 4),
            "threshold": champion_threshold,
            "real_outcome": "Charged Off" if int(y_test.loc[X_shap_sample.index[pos]]) == 1 else "Fully Paid",
            "applicant": applicant_dict,
            "top_shap_factors": local_factors,
            "llm_explanation": explanation,
        }
        llm_cases.append(case_record)
        print(f"\n--- Caso: {case_label} (Prob={prob*100:.2f}% | Real={case_record['real_outcome']}) ---")
        print(explanation)

    summary = {
        "dataset_stats": dataset_stats,
        "split_sizes": {
            "train": int(len(X_train)),
            "val": int(len(X_val)),
            "test": int(len(X_test)),
        },
        "cv_results": cv_results,
        "test_metrics": test_metrics,
        "champion_model": champion_name,
        "top_global_shap_features": top_global_features,
        "llm_model": llm.model_name,
        "total_runtime_sec": round(time.time() - t0, 2),
    }

    (RESULTS_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (RESULTS_DIR / "llm_explanations.json").write_text(
        json.dumps(llm_cases, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n" + "=" * 72)
    print(f"PIPELINE CONCLUÍDO EM {summary['total_runtime_sec']}s! Resultados salvos em {RESULTS_DIR}")
    print("=" * 72)


if __name__ == "__main__":
    run_pipeline()
