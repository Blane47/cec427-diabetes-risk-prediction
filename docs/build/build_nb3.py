import sys, re
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

SRC = r'''
#%% md
# CEC427 — Diabetes Risk Project
## Notebook 3 — DALC Phase 4: Model Building
Follows Section 7 of the approved proposal: split → pipelines → tune three models with 5-fold cross-validation → compare imputation methods → RQ2 (does cleaning help?) → decision threshold → Checkpoint.

**The rule for this notebook:** the test set is created and then locked away. Every number below comes from the **training set only**. The test set is used once, in notebook 4.

Run notebook 1 first, then run these cells from top to bottom with **Shift+Enter**. The tuning cell takes a minute or two.
#%% code
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401  (switches the feature on)
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree

SEED = 42                           # same random numbers every run, so results can be reproduced

# One colour per model, used the same way in every chart
MODEL_COLORS = {"Logistic regression": "#257de0", "Decision tree": "#f47230", "Random forest": "#00b894"}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.grid": True,
    "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "axes.labelcolor": "#666666", "xtick.color": "#666666", "ytick.color": "#666666",
    "axes.titlecolor": "#191919", "lines.linewidth": 2,
    "axes.axisbelow": True,
})
#%% code
ROOT = Path.cwd().parent        # this notebook lives in CEC427-Diabetes-Project/notebooks/
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "outputs" / "figures"
TABLES = ROOT / "outputs" / "tables"
MODELS = ROOT / "outputs" / "models"
MODELS.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(PROCESSED / "diabetes_recoded.csv")      # impossible zeros are NaN, not filled in yet
raw = pd.read_csv(ROOT / "data" / "raw" / "diabetes.csv") # original file, needed for RQ2

X = df.drop(columns="Outcome")
y = df["Outcome"]
print(X.shape, "| missing values still to fill:", X.isna().sum().sum())
#%% md
## Step 1 — Stratified 70/30 split
`stratify=y` keeps the same share of diabetic patients in both parts. We start from `diabetes_recoded.csv` (gaps still empty), because the median-filled file used the medians of **all** patients, including the ones we are about to lock away.
#%% code
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, stratify=y, random_state=SEED)

# Save both parts, so notebook 4 uses exactly the same patients
X_train.assign(Outcome=y_train).to_csv(PROCESSED / "train.csv", index_label="row")
X_test.assign(Outcome=y_test).to_csv(PROCESSED / "test.csv", index_label="row")

pd.DataFrame({"patients": [len(y_train), len(y_test)],
              "diabetic": [y_train.sum(), y_test.sum()],
              "diabetic %": [y_train.mean() * 100, y_test.mean() * 100]},
             index=["train", "test (locked)"]).round(1)
#%% md
## Step 2 — Pipelines: no information leaks
A **pipeline** chains the preparation steps and the model into one object. During cross-validation, the whole chain is re-fitted on each set of training folds, so the fill-in values never see the patients being scored.

- **Impute:** fill the gaps (median or iterative)
- **Scale:** logistic regression only, as planned in notebook 2
- **Model:** with `class_weight="balanced"`, which makes each diabetic patient count for more, to offset the 65/35 imbalance
#%% code
IMPUTERS = {
    "median": SimpleImputer(strategy="median"),
    "iterative": IterativeImputer(random_state=SEED, max_iter=10, min_value=0),  # no negative measurements
}

def make_pipeline(model, scale=False, imputer="median"):
    steps = [("impute", clone(IMPUTERS[imputer]))]
    if scale:
        steps.append(("scale", StandardScaler()))
    steps.append(("model", model))
    return Pipeline(steps)

# For each model: the estimator, whether it needs scaling, and the settings to try
CANDIDATES = {
    "Logistic regression": (LogisticRegression(class_weight="balanced", max_iter=1000), True,
                            {"model__C": [0.01, 0.1, 1, 10]}),
    "Decision tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED), False,
                      {"model__max_depth": [2, 3, 4, 5, 6, 8, None]}),
    "Random forest": (RandomForestClassifier(class_weight="balanced", random_state=SEED), False,
                      {"model__n_estimators": [100, 300], "model__max_depth": [3, 5, 8, None]}),
}
#%% md
## Step 3 — Tune each model with 5-fold cross-validation
The training set is cut into 5 folds. Each setting is trained on 4 folds and scored on the 5th, five times, and the scores are averaged.

**Why we tune on ROC-AUC and not recall:** a model that calls *everybody* diabetic has perfect recall, so tuning on recall alone would reward useless models. ROC-AUC measures how well the model ranks patients. We then handle recall separately, with the decision threshold in Step 7.
#%% code
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
SCORES = ["roc_auc", "recall", "precision", "f1", "accuracy"]

searches = {}
for name, (model, scale, grid) in CANDIDATES.items():
    for imputer in IMPUTERS:
        search = GridSearchCV(make_pipeline(model, scale, imputer), grid, cv=cv, scoring=SCORES,
                              refit="roc_auc", return_train_score=True, n_jobs=-1)
        searches[name, imputer] = search.fit(X_train, y_train)
    print(name, "done")
#%% code
def cv_row(search):
    """The cross-validated scores of a search's best setting."""
    best = search.cv_results_
    i = search.best_index_
    row = {score: best[f"mean_test_{score}"][i] for score in SCORES}
    row["roc_auc spread"] = best["std_test_roc_auc"][i]
    row["recall spread"] = best["std_test_recall"][i]
    row["best settings"] = ", ".join(f"{k.replace('model__', '')}={v}" for k, v in search.best_params_.items())
    return row

tuned = pd.DataFrame({key: cv_row(s) for key, s in searches.items()}).T
tuned.index.names = ["model", "imputation"]
tuned[["roc_auc", "roc_auc spread", "recall", "best settings"]].infer_objects().round(3)
#%% md
## Step 4 — Median or iterative imputation?
Notebook 1 showed that iterative imputation keeps the shape of Insulin better. The table above shows whether that helps prediction.

@@IMPUTE@@
#%% code
final = {name: searches[name, "median"].best_estimator_ for name in CANDIDATES}
for name, pipe in final.items():
    print(f"{name}: {searches[name, 'median'].best_params_}")
#%% md
## Step 5 — Compare the models with the baselines
Two baselines to beat: **always predict "no diabetes"**, and the **glucose-only** logistic regression added in notebook 2.
#%% code
glucose_only = make_pipeline(LogisticRegression(class_weight="balanced"), scale=True)
glucose_cv = cross_validate(glucose_only, X_train[["Glucose"]], y_train, cv=cv, scoring=SCORES)

rows = {"Always predict no diabetes": {"roc_auc": 0.5, "recall": 0.0, "precision": np.nan, "f1": 0.0,
                                       "accuracy": (y_train == 0).mean()},
        "Glucose only": {**{s: glucose_cv[f"test_{s}"].mean() for s in SCORES},
                         "roc_auc spread": glucose_cv["test_roc_auc"].std(),
                         "recall spread": glucose_cv["test_recall"].std()}}
rows.update({name: cv_row(searches[name, "median"]) for name in CANDIDATES})

comparison = pd.DataFrame(rows).T.drop(columns="best settings").astype(float)
comparison.to_csv(TABLES / "cv_model_comparison.csv", index_label="model")
comparison.round(3)
#%% code
fig, axes = plt.subplots(1, 2, figsize=(14, 4.2), sharey=True)
order = comparison.index[::-1]
colors = [MODEL_COLORS.get(name, "#a8a8a8") for name in order]        # baselines in grey

for ax, metric, target in [(axes[0], "roc_auc", 0.80), (axes[1], "recall", 0.70)]:
    values = comparison.loc[order, metric]
    spread = comparison.loc[order, f"{metric} spread"].fillna(0)
    ax.barh(order, values, color=colors, height=0.6)
    has = spread > 0
    ax.errorbar(values[has], order[has], xerr=spread[has], fmt="none", ecolor="#191919", elinewidth=1.3, capsize=4)
    for i, (v, s) in enumerate(zip(values, spread)):
        ax.text(v + s + 0.015, i, f"{v:.2f}", va="center", fontsize=10, color="#191919")
    ax.axvline(target, color="#191919", linestyle="--", linewidth=1.2)
    ax.set_xlim(0, 1.05)
    ax.grid(axis="y", visible=False)
    name = {"roc_auc": "ROC-AUC", "recall": "Recall (threshold 0.50)"}[metric]
    ax.set_title(f"{name}, dashed line = target {target:.2f}")

fig.suptitle("5-fold cross-validation on the training set (black lines: spread between folds)", color="#191919")
plt.tight_layout()
plt.savefig(FIGURES / "cv_model_comparison.png", dpi=150)
plt.show()
#%% md
@@COMPARE@@
#%% md
## Step 6 — Are the models overfitting?
A model that memorises its training patients scores much higher on them than on new ones. The decision tree shows this clearly as it gets deeper.
#%% code
results = searches["Decision tree", "median"].cv_results_
depths = ["none" if d is None else str(d) for d in results["param_model__max_depth"]]

fig, ax = plt.subplots(figsize=(8, 4.5))
ax.plot(depths, results["mean_train_roc_auc"], color="#a8a8a8", linestyle="--", marker="o", label="Patients it trained on")
ax.plot(depths, results["mean_test_roc_auc"], color=MODEL_COLORS["Decision tree"], marker="o", label="New patients (validation folds)")
ax.set_xlabel("Maximum depth of the decision tree")
ax.set_ylabel("ROC-AUC")
ax.set_ylim(0.5, 1.02)
ax.set_title("A deeper tree memorises the training set and predicts worse")
ax.legend(frameon=False, loc="lower left")
plt.tight_layout()
plt.savefig(FIGURES / "tree_depth_overfitting.png", dpi=150)
plt.show()

gap = pd.DataFrame({name: {"train AUC": searches[name, "median"].cv_results_["mean_train_roc_auc"][searches[name, "median"].best_index_],
                           "validation AUC": searches[name, "median"].best_score_} for name in CANDIDATES}).T
gap["gap"] = gap["train AUC"] - gap["validation AUC"]
gap.round(3)
#%% md
@@OVERFIT@@
#%% code
fig, ax = plt.subplots(figsize=(18, 7))
boxes = plot_tree(final["Decision tree"].named_steps["model"], feature_names=list(X.columns),
                  class_names=["No diabetes", "Diabetes"], filled=True, rounded=True, impurity=False,
                  proportion=True, precision=2, fontsize=10, ax=ax)
for box in boxes:                   # same colours as notebook 2: blue = no diabetes, orange = diabetes
    if "class = " in box.get_text():
        box.get_bbox_patch().set_facecolor("#fbc4a3" if "class = Diabetes" in box.get_text() else "#b6d5f8")
ax.set_title("The tuned decision tree: read each box as a yes/no question (left = yes)")
plt.tight_layout()
plt.savefig(FIGURES / "decision_tree.png", dpi=150)
plt.show()
#%% md
**Does it make clinical sense?** @@TREE@@
#%% md
## Step 7 — Choose the decision threshold
Each model gives a patient a risk score from 0 to 1. The **threshold** decides when that score becomes "diabetic". The default is 0.50, but in screening a missed patient costs more than a false alarm, so a lower threshold can be the better choice.

It has to be fixed **now**, on training data. Picking it after seeing the test results would be adjusting the exam to fit the answers.

**Rule, the same for every model:** use the highest threshold that still catches **at least 80%** of the diabetic patients in cross-validation. That leaves a safety margin above the 0.70 target.
#%% code
TARGET_RECALL = 0.80

# Risk score for each training patient, from a model that never saw that patient
scores = {name: cross_val_predict(pipe, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
          for name, pipe in final.items()}

def pick_threshold(y_true, score, target):
    for t in np.arange(0.95, 0.04, -0.01).round(2):
        if recall_score(y_true, score >= t) >= target:
            return float(t)

rows = []
for name, score in scores.items():
    for t in [0.50, pick_threshold(y_train, score, TARGET_RECALL)]:
        flagged = score >= t
        rows.append({"model": name, "threshold": t,
                     "recall": recall_score(y_train, flagged),
                     "precision": precision_score(y_train, flagged),
                     "diabetics missed": int(((y_train == 1) & ~flagged).sum()),
                     "false alarms": int(((y_train == 0) & flagged).sum())})

thresholds = pd.DataFrame(rows)
thresholds.to_csv(TABLES / "threshold_choice.csv", index=False)
thresholds.round(3)
#%% code
BEST = max(CANDIDATES, key=lambda name: searches[name, "median"].best_score_)
chosen = {row["model"]: row["threshold"] for row in rows[1::2]}

grid = np.arange(0.10, 0.81, 0.01)
fig, ax = plt.subplots(figsize=(9, 4.8))
ax.plot(grid, [recall_score(y_train, scores[BEST] >= t) for t in grid], color="#257de0", label="Recall (diabetics caught)")
ax.plot(grid, [precision_score(y_train, scores[BEST] >= t) for t in grid], color="#f47230", linestyle="--",
        label="Precision (alarms that are right)")
for t, label, side in [(chosen[BEST], f"chosen {chosen[BEST]:.2f}", "right"), (0.50, "default 0.50", "left")]:
    ax.axvline(t, color="#191919", linestyle=":", linewidth=1.3)
    ax.text(t + (-0.01 if side == "right" else 0.01), 0.06, label, ha=side, fontsize=10, color="#191919")
ax.set_ylim(0, 1.02)
ax.set_xlabel("Decision threshold")
ax.set_title(f"{BEST}: lowering the threshold catches more patients but raises more false alarms")
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 0.1))
plt.tight_layout()
plt.savefig(FIGURES / "threshold_tradeoff.png", dpi=150)
plt.show()
#%% md
@@THRESH@@
#%% md
## Step 8 — RQ2: does fixing the disguised zeros change performance?
The same models, settings and folds, trained on two versions of the same patients:
- **Cleaned:** impossible zeros treated as missing and filled with the training median
- **Uncleaned:** the raw file, where a missing Insulin reading is a real-looking 0
#%% code
raw_train = raw.loc[X_train.index].drop(columns="Outcome")

rows, fold_auc = [], {}
for name, pipe in final.items():
    for version, data in [("uncleaned", raw_train), ("cleaned", X_train)]:
        result = cross_validate(pipe, data, y_train, cv=cv, scoring=SCORES)
        fold_auc[name, version] = result["test_roc_auc"]
        rows.append({"model": name, "data": version, **{s: result[f"test_{s}"].mean() for s in SCORES}})

rq2 = pd.DataFrame(rows).set_index(["model", "data"])
rq2.to_csv(TABLES / "rq2_cleaning_effect.csv")

change = pd.DataFrame({name: {"AUC change": (fold_auc[name, "cleaned"] - fold_auc[name, "uncleaned"]).mean(),
                              "recall change": rq2.loc[(name, "cleaned"), "recall"] - rq2.loc[(name, "uncleaned"), "recall"],
                              "folds where cleaning helped AUC": f"{(fold_auc[name, 'cleaned'] > fold_auc[name, 'uncleaned']).sum()} of 5"}
                       for name in final}).T
display(rq2.round(3), change.infer_objects().round(3))
#%% md
@@RQ2@@
#%% md
## Step 9 — Save everything for notebook 4
Each pipeline is trained on the **whole training set** and saved with its threshold, so Phase 5 only has to open the files and score the test set once.
#%% code
glucose_only.fit(X_train[["Glucose"]], y_train)
for name, pipe in {**final, "Glucose only": glucose_only}.items():
    joblib.dump(pipe, MODELS / f"{name.lower().replace(' ', '_')}.joblib")

choices = {"seed": SEED, "imputation": "median", "best_model_in_cv": BEST, "target_recall": TARGET_RECALL,
           "thresholds": chosen,
           "settings": {name: {k.replace("model__", ""): v for k, v in searches[name, "median"].best_params_.items()}
                        for name in CANDIDATES}}
(MODELS / "model_choices.json").write_text(json.dumps(choices, indent=2), encoding="utf-8")
print(json.dumps(choices, indent=2))
#%% md
@@CHECK@@
'''

TEXT = {}
exec(open(sys.argv[2], encoding="utf8").read(), TEXT) if len(sys.argv) > 2 else None
P = TEXT.get("P", {})
SRC = re.sub(r"@@(\w+)@@", lambda m: P.get(m.group(1), "TODO " + m.group(1)).strip(), SRC)
cells = []
for kind, body in re.findall(r"#%% (md|code)\n(.*?)(?=\n#%% |\Z)", SRC, flags=re.S):
    cells.append((new_markdown_cell if kind == "md" else new_code_cell)(body.strip("\n")))
nb = new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbformat.validate(nb)
nbformat.write(nb, sys.argv[1])
print("wrote", sys.argv[1], len(cells), "cells; TODO left:", SRC.count("TODO "))
