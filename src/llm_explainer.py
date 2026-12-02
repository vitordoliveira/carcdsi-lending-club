"""Camada de explicabilidade em linguagem natural via LLM local (Hugging Face Transformers).

Executa localmente em CPU sem necessidade de chave de API ou instalação externa (como Ollama),
utilizando o modelo aberto Qwen/Qwen2.5-0.5B-Instruct.
"""

from __future__ import annotations

from typing import Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_LLM_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"


def classify_risk_tier(prob: float) -> str:
    """Categoriza o solicitante em faixas de risco conforme a probabilidade de inadimplência."""
    if prob < 0.35:
        return "Baixo Risco"
    if prob < 0.60:
        return "Risco Moderado"
    return "Alto Risco"


class LocalCreditLLMExplainer:
    """Gera pareceres de análise de crédito em português a partir da saída do modelo ML + SHAP."""

    def __init__(self, model_name: str = DEFAULT_LLM_MODEL) -> None:
        self.model_name = model_name
        print(f"Carregando LLM local ({self.model_name}) via Hugging Face Transformers...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name,
            dtype=torch.float32,
        )
        self.model.eval()

    def build_prompt(
        self,
        applicant: Dict[str, object],
        default_prob: float,
        threshold: float,
        local_factors: List[Dict[str, object]],
    ) -> List[Dict[str, str]]:
        risk_tier = classify_risk_tier(default_prob)
        decision = "RECUSA / REVISÃO CRITERIOSA" if default_prob >= threshold else "APROVAÇÃO RECOMENDADA"

        factors_text = "\n".join(
            f"- {f['label_pt']}: impacto SHAP {f['shap_value']:+.4f} ({f['direction']})"
            for f in local_factors
        )

        user_msg = (
            "Você é um analista sênior de risco de crédito. Redija um parecer técnico conciso "
            "(1 parágrafo de 4 a 6 frases, em português do Brasil) explicando a decisão do modelo "
            "de Machine Learning para o solicitante abaixo, citando os principais fatores de risco "
            "e recomendação prática.\n\n"
            f"Dados do solicitante:\n"
            f"- Valor solicitado: US$ {applicant.get('loan_amnt', 0):,.2f}\n"
            f"- Prazo: {int(applicant.get('term_months', 36))} meses\n"
            f"- Taxa de juros: {applicant.get('int_rate_num', 0):.2f}%\n"
            f"- Renda anual: US$ {applicant.get('annual_inc', 0):,.2f}\n"
            f"- DTI (dívida/renda): {applicant.get('dti', 0):.2f}%\n"
            f"- Finalidade: {applicant.get('purpose', 'N/A')}\n\n"
            f"Resultado do Modelo de ML:\n"
            f"- Probabilidade estimada de inadimplência (Charged Off): {default_prob * 100:.2f}%\n"
            f"- Faixa de risco: {risk_tier}\n"
            f"- Recomendação do limiar ({threshold:.2f}): {decision}\n\n"
            f"Principais fatores SHAP:\n{factors_text}\n\n"
            "Parecer técnico:"
        )

        return [
            {
                "role": "system",
                "content": (
                    "Você é um especialista em risco de crédito que explica predições de "
                    "modelos de Machine Learning de forma clara, objetiva e em português do Brasil."
                ),
            },
            {"role": "user", "content": user_msg},
        ]

    def generate_explanation(
        self,
        applicant: Dict[str, object],
        default_prob: float,
        threshold: float,
        local_factors: List[Dict[str, object]],
        max_new_tokens: int = 220,
    ) -> str:
        messages = self.build_prompt(applicant, default_prob, threshold, local_factors)
        prompt_text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
        inputs = self.tokenizer(prompt_text, return_tensors="pt")
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.1,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        generated_ids = outputs[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        return text
