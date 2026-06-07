# House Prices — Advanced Regression Techniques

Solução para a competição [House Prices - Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques) do Kaggle.

**Objetivo:** prever o preço de venda de imóveis em Ames, Iowa, usando 79 variáveis explicativas.  
**Métrica:** RMSE calculado sobre o logaritmo do preço (`log(SalePrice)`).

---

## Estrutura do Projeto

```
.
├── train.csv                        # Dados de treino com SalePrice
├── test.csv                         # Dados de teste para submissão
├── data_description.txt             # Dicionário das 79 variáveis
├── sample_submission.csv            # Formato esperado pelo Kaggle
├── requirements.txt                 # Dependências Python
│
├── 01_eda.ipynb                     # Análise exploratória dos dados
├── 02_preprocessing.ipynb           # Pré-processamento e feature engineering
├── 03_model_baseline.ipynb          # Ridge Regression (baseline)
└── 04_model_advanced.ipynb          # Random Forest, LightGBM, XGBoost + ensemble
```

---

## Como Reproduzir

### 1. Configurar o ambiente

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/Mac
# .venv\Scripts\activate           # Windows

pip install -r requirements.txt
```

### 2. Executar os notebooks em ordem

```bash
jupyter notebook
```

| Notebook | Descrição |
|----------|-----------|
| `01_eda.ipynb` | Distribuição do target, valores faltantes, correlações, boxplots |
| `02_preprocessing.ipynb` | Imputação, criação de features, one-hot encoding — gera os CSVs processados |
| `03_model_baseline.ipynb` | Ridge com validação cruzada e busca de alpha — gera `submission_baseline_ridge.csv` |
| `04_model_advanced.ipynb` | RF + LightGBM + XGBoost + ensemble — gera `submission_ensemble.csv` |

> **Atenção:** execute `02_preprocessing.ipynb` antes dos notebooks de modelagem, pois ele gera os arquivos `X_train.csv`, `y_train.csv`, `X_test.csv` e `test_ids.csv`.

---

## Feature Engineering

Além das 79 variáveis originais, foram criadas:

| Feature | Fórmula |
|---------|---------|
| `TotalSF` | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF` |
| `HouseAge` | `YrSold - YearBuilt` |
| `RemodAge` | `YrSold - YearRemodAdd` |
| `TotalBath` | `FullBath + 0.5×HalfBath + BsmtFullBath + 0.5×BsmtHalfBath` |
| `TotalPorchSF` | soma de todas as áreas de varanda |
| `HasPool` / `HasFireplace` / `HasGarage` | indicadores binários |

---

## Resultados (Validação Cruzada 5-Fold)

| Modelo | RMSE CV |
|--------|---------|
| Ridge (baseline) | ~0.132 |
| Random Forest | ~0.140 |
| LightGBM | ~0.118 |
| XGBoost | ~0.120 |
| **Ensemble (média)** | **~0.115** |

---

## Submissão no Kaggle

```bash
kaggle competitions submit \
  -c house-prices-advanced-regression-techniques \
  -f submission_ensemble.csv \
  -m "Ensemble: Ridge + RF + LGBM + XGB"
```

---

## Tecnologias

- Python 3.10+
- pandas, numpy, matplotlib, seaborn
- scikit-learn, LightGBM, XGBoost
- Kaggle API
