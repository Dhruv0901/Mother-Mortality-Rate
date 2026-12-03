<div align="center">

# Mother Mortality Rate

**Predicting female adult mortality in Australia from 60 years of World Bank socioeconomic indicators**

![Python](https://img.shields.io/badge/Python-3.x-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-regressor-189AB4)
![DVC](https://img.shields.io/badge/DVC-pipeline-13ADC7?logo=dvc&logoColor=white)
![AWS S3](https://img.shields.io/badge/AWS%20S3-remote%20storage-569A31?logo=amazons3&logoColor=white)

</div>

This project looks at how economic, healthcare and demographic factors relate to women's mortality in Australia. Starting from a Kaggle dataset of **1,477 indicators across 1960 to 2022**, it cleans and filters the features, compares three regression models, and packages the best approach as a reproducible **DVC pipeline** with data versioned on **AWS S3**.

<table>
<tr>
<td align="center"><b>1,477</b><br>indicators in the raw data</td>
<td align="center"><b>878</b><br>dropped for &gt;50% missing values</td>
<td align="center"><b>342</b><br>selected with |r| &ge; 0.35</td>
<td align="center"><b>0.992</b><br>best validation R² (XGBoost)</td>
</tr>
</table>

---

## The trend

The target is **adult female mortality (per 1,000 female adults)**. It fell by almost two thirds over the period, from about 116 in 1960 to about 42 in 2020, with the steepest decline between the mid 1970s and early 2000s.

<p align="center">
  <img src="assets/mortality_trend.png" width="85%" alt="Adult female mortality in Australia, 1960 to 2020">
</p>

## What moves with it

After dropping sparse columns and mean-imputing the rest, every remaining indicator was ranked by its correlation with the target. The strongest signals are other health outcomes, especially infant and under-5 mortality, along with survival to 65 and life expectancy.

<p align="center">
  <img src="assets/feature_relationships.png" width="95%" alt="Scatter plots of the target against four of the most correlated indicators">
</p>

| Indicator | Pearson r |
|:--|--:|
| Mortality rate, adult, male (per 1,000 male adults) | 0.995 |
| Mortality rate, infant, male (per 1,000 live births) | 0.980 |
| Mortality rate, infant (per 1,000 live births) | 0.980 |
| Survival to age 65, female (% of cohort) | -0.980 |
| Life expectancy at birth, female (years) | -0.973 |
| Adolescent fertility rate (births per 1,000 women ages 15-19) | 0.952 |

## Models

Features were standardised and split 80/20 (50 training years, 13 validation years). Each model was tuned with cross-validated search.

| Model | Search | Val RMSE | Val MAE | Val MAPE | Val R² |
|:--|:--|--:|--:|--:|--:|
| Neural Network (MLP) | GridSearchCV, 5-fold | 5.51 | 4.23 | 5.35% | 0.963 |
| Random Forest | RandomizedSearchCV, 3-fold | 7.44 | 3.80 | 5.26% | 0.933 |
| **XGBoost** | RandomizedSearchCV, 3-fold | **2.54** | **1.84** | **2.46%** | **0.992** |

<p align="center">
  <img src="assets/model_comparison.png" width="90%" alt="Validation R² and RMSE for each model">
</p>

XGBoost gave the lowest error, so it is the model used in the production pipeline. The neural network's predictions on the held-out years track the true values closely across the whole range:

<p align="center">
  <img src="assets/nn_true_vs_predicted.png" width="55%" alt="True vs predicted values for the neural network">
</p>

## Pipeline

The notebook work is refactored into four DVC stages, each a standalone script with logging and parameters read from `params.yaml`. Running `dvc repro` rebuilds only the stages whose code, data or parameters changed.

```mermaid
flowchart LR
    A[(australia_economic.csv)] --> B[data_ingestion<br/>drop sparse columns<br/>mean impute, 70/30 split]
    B --> C[feature_selection<br/>Spearman correlation<br/>keep abs r >= 0.35]
    C --> D[model_training<br/>XGBRegressor]
    D --> E[model_evaluation<br/>RMSE, MAE, MAPE, R²]
    E --> F[[reports/metrics.json<br/>dvclive]]
    S[(AWS S3<br/>DVC remote)] -.-> B
```

| Stage | Script | Output |
|:--|:--|:--|
| Data ingestion | `src/data_ingestion.py` | `data/raw/` |
| Feature selection | `src/feature_selection.py` | `data/processed/` |
| Model training | `src/model_training.py` | `models/model.pkl` |
| Model evaluation | `src/model_evaluation.py` | `reports/metrics.json` |

<details>
<summary><b>Pipeline parameters</b> (<code>params.yaml</code>)</summary>

```yaml
data_ingestion:
  test_size: 0.3
  target_variable: "Mortality rate, adult, female (per 1,000 female adults)"

feature_selection:
  TOP_K: 30
  MIN_ABS_CORR: 0.35
  CORR_METHOD: "spearman"

model_training:
  model_n_estimators: 300
  model_max_depth: 3
  model_learning_rate: 0.01
  model_subsample: 0.7
  model_colsample_bytree: 0.85
  model_min_child_weight: 3
  random_state: 42
```
</details>

## Repository structure

```
Mother-Mortality-Rate/
├── experiments/
│   ├── Mother_Mortality_Rate.ipynb   # exploration, feature analysis, model comparison
│   └── australia_economic.csv        # Kaggle / World Bank indicators, 1960-2022
├── src/                              # DVC pipeline stages
├── dvclive/                          # experiment tracking output
├── dvc.yaml  dvc.lock                # pipeline definition and lock file
└── params.yaml                       # pipeline parameters
```

## Running it

```bash
git clone https://github.com/Dhruv0901/Mother-Mortality-Rate.git
cd Mother-Mortality-Rate
pip install pandas numpy scikit-learn xgboost pyyaml dvc dvclive

dvc repro            # run the full pipeline
dvc metrics show     # view evaluation metrics
```

To explore the analysis instead, open [`experiments/Mother_Mortality_Rate.ipynb`](experiments/Mother_Mortality_Rate.ipynb).

## Limitations

- The dataset has one row per year, so the models are trained on only 63 observations. Results on 13 validation years should be read as indicative.
- Several top features are themselves mortality measures that move almost in lockstep with the target, which makes the prediction task easier than it would be with purely economic inputs.
- Imputation and scaling in the notebook are fit before the train/validation split. Fitting them on the training set only would give a stricter estimate.
