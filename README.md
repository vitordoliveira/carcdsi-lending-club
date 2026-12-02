# Sistema Inteligente de Análise Preditiva de Risco de Crédito (CARCDSI)

Projeto Final da disciplina **Ciência de Dados e Sistemas Inteligentes (CARCDSI)** — 6º Módulo de Tecnologia em Análise e Desenvolvimento de Sistemas (IFSP Câmpus Caraguatatuba).

## Integrantes
- **David Rocha Alves** — `CG3034356`
- **Vitor de Oliveira Rodrigues** — `CG3028704`

## Visão Geral
O sistema realiza a previsão de inadimplência (*Fully Paid* vs. *Charged Off*) sobre o **Lending Club Dataset**, integrando:
1. **Pré-processamento sem *data leakage*:** filtragem de contratos consolidados (`38.577` registros), remoção de 14 variáveis pós-concessão e engenharia de atributos financeiros (`loan_to_income`, `installment_to_monthly_inc`, `open_acc_ratio`, `credit_history_years`).
2. **Modelagem comparativa de Machine Learning:** Regressão Logística, Árvore de Decisão, Random Forest e XGBoost avaliados via `StratifiedKFold` (5-fold) e conjunto de teste cego com métricas para classes desbalanceadas (`PR-AUC`, `ROC-AUC`, `F1-Score`, `Recall`, `Precisão`, `KS`, `Log-Loss` e Matriz de Confusão).
3. **Explicabilidade SHAP + LLM Local:** extração de importância global e local via **SHAP** integrada ao modelo de linguagem aberto **`Qwen/Qwen2.5-0.5B-Instruct`** (via Hugging Face `transformers`, executado localmente em CPU sem necessidade de chave de API ou serviços externos) para gerar pareceres técnicos em português.

## Estrutura do Repositório
```text
carcdsi-lending-club/
├── data/                    # Dataset Lending Club (baixado automaticamente se ausente)
├── src/
│   ├── preprocessing.py     # Limpeza, remoção de data leakage e ColumnTransformer
│   ├── models.py            # Pipelines dos 4 modelos de Machine Learning
│   ├── evaluation.py        # Métricas para dados desbalanceados e geração de gráficos
│   ├── explainability.py    # Explicabilidade global e local com SHAP
│   └── llm_explainer.py     # Camada LLM local (Qwen2.5-0.5B-Instruct)
├── results/                 # Métricas (JSON/CSV), gráficos (PNG) e pareceres do LLM
├── artigo-sbc/              # Artigo científico em LaTeX no template oficial da SBC
├── entregavel-2/            # PDF do Entregável 2
├── entregavel-final/        # integrantes.txt, roteiro do pitch e guia do relato
├── main.py                  # Pipeline completo end-to-end
├── predict_example.py       # Demonstração de inferência para um novo solicitante
└── requirements.txt
```

## Como Executar

1. **Crie e ative o ambiente virtual:**
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .\.venv\Scripts\Activate.ps1
   # Linux/macOS:
   source .venv/bin/activate
   ```

2. **Instale as dependências:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Execute o pipeline completo (pré-processamento, treino, avaliação, SHAP e LLM):**
   ```bash
   python main.py
   ```

4. **Teste a inferência em um novo solicitante:**
   ```bash
   python predict_example.py
   ```

## Principais Resultados Obtidos (Conjunto de Teste — 5.787 empréstimos)

| Modelo | ROC-AUC | PR-AUC | F1-Score | Recall | Precisão | Acurácia | KS | Log-Loss |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 0,7054 | **0,2880** | **0,3596** | 0,5652 | **0,2637** | 0,7064 | 0,3063 | 0,6174 |
| Decision Tree | 0,6763 | 0,2493 | 0,3287 | 0,4787 | 0,2503 | **0,7149** | 0,2721 | 0,6302 |
| Random Forest | 0,7027 | 0,2868 | 0,3487 | 0,5379 | 0,2580 | 0,7069 | **0,3070** | **0,5714** |
| **XGBoost** | **0,7058** | 0,2870 | 0,3499 | **0,5853** | 0,2495 | 0,6827 | 0,2980 | 0,5879 |
