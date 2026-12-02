"""Script de demonstração: avalia um novo solicitante com o modelo campeão + SHAP + LLM local."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.explainability import compute_shap_values, extract_local_factors
from src.llm_explainer import LocalCreditLLMExplainer, classify_risk_tier
from src.preprocessing import load_and_prepare_dataframe

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "results" / "models" / "champion_model.joblib"
DATA_PATH = BASE_DIR / "data" / "loan.csv"


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Modelo treinado não encontrado. Execute primeiro: python main.py"
        )

    bundle = joblib.load(MODEL_PATH)
    pipeline = bundle["pipeline"]
    threshold = bundle["threshold"]
    model_name = bundle["model_name"]

    X_all, _, _ = load_and_prepare_dataframe(DATA_PATH)
    X_bg = X_all.sample(n=200, random_state=42)

    # Exemplo de novo solicitante de crédito
    sample = pd.DataFrame(
        [
            {
                "loan_amnt": 18000.0,
                "term_months": 60.0,
                "int_rate_num": 16.49,
                "installment": 442.50,
                "annual_inc": 42000.0,
                "dti": 24.8,
                "emp_length_years": 2.0,
                "delinq_2yrs": 1.0,
                "inq_last_6mths": 3.0,
                "open_acc": 9.0,
                "pub_rec": 0.0,
                "revol_bal": 15200.0,
                "revol_util_num": 78.5,
                "total_acc": 16.0,
                "pub_rec_bankruptcies": 0.0,
                "credit_history_years": 6.5,
                "grade_num": 4.0,
                "sub_grade_num": 18.0,
                "loan_to_income": 18000.0 / 42000.0,
                "installment_to_monthly_inc": 442.50 / (42000.0 / 12.0),
                "open_acc_ratio": 9.0 / 16.0,
                "home_ownership": "RENT",
                "verification_status": "Verified",
                "purpose": "debt_consolidation",
            }
        ]
    )

    prob = float(pipeline.predict_proba(sample)[0, 1])
    shap_vals, _, feature_names = compute_shap_values(pipeline, X_bg, sample)
    factors = extract_local_factors(shap_vals[0], feature_names, top_k=5)

    llm = LocalCreditLLMExplainer()
    explanation = llm.generate_explanation(
        applicant=sample.iloc[0].to_dict(),
        default_prob=prob,
        threshold=threshold,
        local_factors=factors,
    )

    print(f"\nModelo: {model_name}")
    print(f"Probabilidade de inadimplência: {prob * 100:.2f}% ({classify_risk_tier(prob)})")
    print(f"Decisão (threshold={threshold:.2f}): {'RECUSAR/REVISAR' if prob >= threshold else 'APROVAR'}")
    print("\nParecer gerado pelo LLM local:")
    print(explanation)


if __name__ == "__main__":
    main()
