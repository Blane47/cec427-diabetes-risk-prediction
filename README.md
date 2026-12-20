# Diabetes Risk Prediction (CEC427 course project)

A data analytics project for **CEC427: Fundamentals of Data Analytics**, College of Technology, University of Buea.
It predicts diabetes from routine clinical measurements in the Pima Indians Diabetes dataset (768 patients).
The work follows the six phases of the **Data Analytics Lifecycle (DALC)**, with one Jupyter notebook per phase.

## Result
On 231 patients the models had never seen, the **random forest** reached:
- **Recall 0.83**: it caught 67 of 81 diabetic patients. The target was 0.70.
- **ROC-AUC 0.84**: the target was 0.80.

The project therefore meets its success criteria.

| Hypothesis | Decision |
|---|---|
| IH1: glucose is the strongest predictor | Accepted |
| IH2: high BMI and older age interact | Rejected |
| IH3: random forest beats logistic regression and a decision tree | Rejected (tied with logistic regression) |

Fixing the disguised zeros in the data made no measurable difference to the results on the test set (research question RQ2).

![ROC curves on the test set](outputs/figures/roc_curves_test.png)

## Notebooks
| Notebook | DALC phase |
|---|---|
| `notebooks/01_data_preparation.ipynb` | 2. Data preparation: disguised zeros, imputation |
| `notebooks/02_model_planning.ipynb` | 3. Model planning: exploration, correlations, first look at the hypotheses |
| `notebooks/03_model_building.ipynb` | 4. Model building: 70/30 split, 5-fold cross-validation, cut-offs chosen on training data only |
| `notebooks/04_communicate_results.ipynb` | 5. Communicate results: one-time test-set evaluation, hypothesis tests |

Phase 1 (Discovery) is the approved proposal in `reports/proposal/`.

## Run it
You need Python 3 with pandas, scikit-learn, seaborn, matplotlib and statsmodels; Anaconda includes all of them.

1. Open the project in Jupyter. On Windows with Anaconda in `E:\Anaconda`, run `Open in Jupyter.bat`.
2. Run notebooks 01 to 04 in order: each one reads files that the one before it saves.

## Folder layout
- `data/raw/`: the original dataset, never edited
- `data/processed/`: the cleaned data and the train/test split
- `outputs/`: figures, result tables and the trained models
- `screenshots/`: notebook outputs for the report
- `docs/`: the working guide and the scripts that generate notebooks 02 to 04
- `archive/r-version/`: an early version in R, kept for reference

## Data
The Pima Indians Diabetes dataset comes from the National Institute of Diabetes and Digestive and Kidney Diseases.
It is distributed through the UCI Machine Learning Repository and Kaggle.
