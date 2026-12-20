import sys, re
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

SRC = r'''
#%% md
# CEC427 — Diabetes Risk Project
## Notebook 4 — DALC Phase 5: Communicate Results
Follows Section 8 of the approved proposal: score the models on the test set → compare with the success criteria → accept or reject IH1, IH2 and IH3 → findings, caveats and future work.

The 231 test patients were locked away in notebook 3. Here they are used **once**. Nothing is tuned in this notebook: the models, their settings and their cut-offs are loaded exactly as notebook 3 saved them.

Run notebooks 1 and 3 first, then run these cells from top to bottom with **Shift+Enter**.
#%% md
## Step 1 — Fix the rules before looking
These rules were written down before any test score was calculated, so the results cannot influence them.

| Question | Rule |
|---|---|
| **Success** (proposal 4.8) | The best model from notebook 3, **random forest**, reaches recall ≥ 0.70 **and** ROC-AUC ≥ 0.80 on the test set |
| **Failure** (proposal 4.8) | Recall stays below 0.60, or no model beats always predicting "no diabetes" |
| **IH1** Glucose is the strongest predictor | Accept if Glucose ranks first in **both** the random-forest importances and the logistic-regression coefficients |
| **IH2** High BMI and older age interact | Accept if the BMI × Age term in a logistic regression is positive and its 95% confidence interval is above 0 |
| **IH3** Random forest is the best model | Accept if random forest has the highest ROC-AUC **and** its lead over each other model is clear (95% interval of the difference above 0) |

Each model uses the cut-off chosen on training data in notebook 3.
#%% code
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm

from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)

SEED = 42
# Same colours as notebook 3; baselines in grey
MODEL_COLORS = {"Logistic regression": "#257de0", "Decision tree": "#f47230", "Random forest": "#00b894",
                "Glucose only": "#8a8a8a"}
MODELS_3 = ["Logistic regression", "Decision tree", "Random forest"]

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

choices = json.loads((MODELS / "model_choices.json").read_text(encoding="utf-8"))
BEST = choices["best_model_in_cv"]
THRESHOLDS = {**choices["thresholds"], "Glucose only": 0.50}   # no cut-off was tuned for the baseline
models = {name: joblib.load(MODELS / f"{name.lower().replace(' ', '_')}.joblib") for name in THRESHOLDS}

train = pd.read_csv(PROCESSED / "train.csv", index_col="row")
test = pd.read_csv(PROCESSED / "test.csv", index_col="row")
X_train, y_train = train.drop(columns="Outcome"), train["Outcome"]
X_test, y_test = test.drop(columns="Outcome"), test["Outcome"]

print("Best model in notebook 3:", BEST)
print("Cut-offs:", THRESHOLDS)
print(f"Test set: {len(y_test)} patients, {y_test.sum()} diabetic")
print("Patients in both sets:", len(X_train.index.intersection(X_test.index)))
#%% md
## Step 2 — Open the test set
Every model gives each test patient a risk score from 0 to 1. A patient is flagged as diabetic when the score reaches the model's cut-off.
#%% code
def risk(name, X):
    """Risk score (0 to 1) from a saved model."""
    X = X[["Glucose"]] if name == "Glucose only" else X
    return models[name].predict_proba(X)[:, 1]

def scores_at(y, score, cutoff):
    flagged = score >= cutoff
    return {"cut-off": cutoff, "ROC-AUC": roc_auc_score(y, score), "recall": recall_score(y, flagged),
            "precision": precision_score(y, flagged), "F1": f1_score(y, flagged),
            "accuracy": accuracy_score(y, flagged),
            "missed": int(((y == 1) & ~flagged).sum()), "false alarms": int(((y == 0) & flagged).sum())}

test_risk = {name: risk(name, X_test) for name in models}

rows = {"Always predict no diabetes": {"ROC-AUC": 0.5, "recall": 0.0, "F1": 0.0, "accuracy": (y_test == 0).mean(),
                                       "missed": int(y_test.sum()), "false alarms": 0}}
for name in ["Glucose only"] + MODELS_3:
    rows[name] = scores_at(y_test, test_risk[name], THRESHOLDS[name])

results = pd.DataFrame(rows).T[["cut-off", "ROC-AUC", "recall", "precision", "F1", "accuracy", "missed", "false alarms"]]
results = results.astype({"missed": int, "false alarms": int})
results.to_csv(TABLES / "test_results.csv", index_label="model")
results.round(3)
#%% md
@@RESULTS@@
#%% code
fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))
words = [["Correctly cleared", "False alarm"], ["Missed", "Caught"]]

for ax, name in zip(axes, MODELS_3):
    cm = confusion_matrix(y_test, test_risk[name] >= THRESHOLDS[name])
    share = cm / cm.sum(axis=1, keepdims=True)           # share of each actual group, sets the shade
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1.5)
    for r in range(2):
        for c in range(2):
            ax.text(c, r, f"{cm[r, c]}", ha="center", va="center", fontsize=20, color="#191919")
            ax.text(c, r + 0.27, f"{words[r][c]} ({share[r, c]:.0%})", ha="center", va="center", fontsize=10, color="#191919")
    ax.set_xticks([0, 1], ["No diabetes", "Diabetes"])
    ax.set_yticks([0, 1], ["No diabetes", "Diabetes"])
    ax.set_xlabel("Model says")
    ax.set_title(f"{name} (cut-off {THRESHOLDS[name]:.2f})")
    ax.grid(False)
    ax.spines[:].set_visible(False)
axes[0].set_ylabel("Actually")

plt.tight_layout()
plt.savefig(FIGURES / "confusion_matrices.png", dpi=150)
plt.show()
#%% code
fig, ax = plt.subplots(figsize=(7.5, 6.5))
for name in ["Glucose only"] + MODELS_3:
    fpr, tpr, _ = roc_curve(y_test, test_risk[name])
    ax.plot(fpr, tpr, color=MODEL_COLORS[name], linestyle=":" if name == "Glucose only" else "-",
            label=f"{name} (AUC {results.loc[name, 'ROC-AUC']:.2f})")
for name in MODELS_3:                                    # mark where each chosen cut-off sits on its curve
    flagged = test_risk[name] >= THRESHOLDS[name]
    ax.plot(flagged[y_test == 0].mean(), flagged[y_test == 1].mean(), "o", markersize=8,
            color=MODEL_COLORS[name], markeredgecolor="#191919", markeredgewidth=1, zorder=5)
ax.plot([0, 1], [0, 1], color="#c2c2c2", linestyle="--", linewidth=1.2)
ax.text(0.62, 0.57, "coin toss (0.50)", rotation=40, fontsize=9, color="#666666")
ax.axhline(0.70, color="#191919", linestyle=":", linewidth=1)
ax.text(0.995, 0.685, "recall target 0.70", ha="right", va="top", fontsize=9, color="#191919")
ax.set_xlabel("False alarm rate (share of healthy patients flagged)")
ax.set_ylabel("Recall (share of diabetic patients caught)")
ax.set_title("ROC curves on the test set (dots = chosen cut-offs)")
ax.legend(frameon=False, loc="lower right")

plt.tight_layout()
plt.savefig(FIGURES / "roc_curves_test.png", dpi=150)
plt.show()
#%% md
@@CURVES@@
#%% md
## Step 3 — Success or failure?
The test set has only 81 diabetic patients, so another group of patients would give slightly different scores. To show how much, we redraw the test patients at random **2,000 times** (a *bootstrap*) and report the range that holds 95% of the results.
#%% code
rng = np.random.default_rng(SEED)
y_arr = y_test.to_numpy()
draws = []
while len(draws) < 2000:
    pick = rng.integers(0, len(y_arr), len(y_arr))       # same patients for every model, so differences are fair
    if 0 < y_arr[pick].sum() < len(pick):
        draws.append(pick)

boot = {(name, "ROC-AUC"): np.array([roc_auc_score(y_arr[p], test_risk[name][p]) for p in draws]) for name in models}
for name in models:
    flagged = test_risk[name] >= THRESHOLDS[name]
    boot[name, "recall"] = np.array([flagged[p][y_arr[p] == 1].mean() for p in draws])

def interval(values):
    return np.percentile(values, [2.5, 97.5])

rows = []
for name in MODELS_3:
    for metric, target in [("recall", 0.70), ("ROC-AUC", 0.80)]:
        low, high = interval(boot[name, metric])
        value = results.loc[name, metric]
        rows.append({"model": name, "measure": metric, "test score": value, "95% low": low, "95% high": high,
                     "target": target, "reached": "yes" if value >= target else "no"})
criteria = pd.DataFrame(rows)
criteria.to_csv(TABLES / "success_criteria.csv", index=False)

best_recall, best_auc = results.loc[BEST, "recall"], results.loc[BEST, "ROC-AUC"]
success = best_recall >= 0.70 and best_auc >= 0.80
print(f"{BEST}: recall {best_recall:.3f}, ROC-AUC {best_auc:.3f} -> success criteria met: {success}")
criteria.round(3)
#%% code
cv = pd.read_csv(TABLES / "cv_model_comparison.csv", index_col=0)
chosen = pd.read_csv(TABLES / "threshold_choice.csv").groupby("model").last()     # last row = chosen cut-off
compare = pd.DataFrame({"training AUC (cross-validation)": cv.loc[MODELS_3, "roc_auc"],
                        "test AUC": results.loc[MODELS_3, "ROC-AUC"],
                        "training recall at the cut-off": chosen.loc[MODELS_3, "recall"],
                        "test recall": results.loc[MODELS_3, "recall"]})
compare.round(3)
#%% md
@@CRITERIA@@
#%% md
## Step 4 — RQ2: what if the disguised zeros had not been fixed?
Each model is trained again with the **same settings** on the **uncleaned** training data, where a missing Insulin reading is a real-looking 0, and scored on the uncleaned version of the same test patients. The proposal asks for this on the best model; logistic regression is added because the two were tied in notebook 3.
#%% code
raw = pd.read_csv(ROOT / "data" / "raw" / "diabetes.csv")
rows, raw_risk = [], {}
for name in [BEST, "Logistic regression"]:
    dirty = clone(models[name]).fit(raw.loc[X_train.index, X_train.columns], y_train)
    raw_risk[name] = dirty.predict_proba(raw.loc[X_test.index, X_test.columns])[:, 1]
    gain = [roc_auc_score(y_arr[p], test_risk[name][p]) - roc_auc_score(y_arr[p], raw_risk[name][p]) for p in draws]
    for version, score in [("uncleaned", raw_risk[name]), ("cleaned", test_risk[name])]:
        rows.append({"model": name, "data": version, **scores_at(y_test, score, THRESHOLDS[name])})
    low, high = interval(gain)
    print(f"{name}: cleaning changes ROC-AUC by {roc_auc_score(y_test, test_risk[name]) - roc_auc_score(y_test, raw_risk[name]):+.3f}"
          f"  (95% interval {low:+.3f} to {high:+.3f})")

rq2 = pd.DataFrame(rows).set_index(["model", "data"])
rq2.to_csv(TABLES / "rq2_test.csv")
rq2[["ROC-AUC", "recall", "precision", "F1", "missed", "false alarms"]].round(3)
#%% md
@@RQ2@@
#%% md
## Step 5 — IH1: is glucose the strongest predictor?
- **Random-forest importance:** how much each variable helps the trees separate the two groups. The eight values add up to 1.
- **Logistic-regression coefficient:** the variables were standardised, so the sizes can be compared directly. The **odds ratio** says how much the odds of diabetes multiply when the variable rises by one standard deviation.
- **Permutation importance** (extra check, not part of the rule): how much the random forest's test ROC-AUC drops when one variable is shuffled. Random-forest importances can be biased, so a second method is a useful check.
#%% code
perm = permutation_importance(models["Random forest"], X_test, y_test, scoring="roc_auc", n_repeats=50, random_state=SEED)
importance = pd.DataFrame({
    "forest importance": models["Random forest"].named_steps["model"].feature_importances_,
    "logistic coefficient": models["Logistic regression"].named_steps["model"].coef_[0],
    "AUC drop when shuffled": perm.importances_mean,
}, index=X_train.columns)
importance.insert(2, "odds ratio", np.exp(importance["logistic coefficient"]))
importance = importance.sort_values("forest importance", ascending=False)
importance.to_csv(TABLES / "variable_importance.csv", index_label="variable")

ih1 = importance["forest importance"].idxmax() == "Glucose" and importance["logistic coefficient"].abs().idxmax() == "Glucose"
print("Glucose ranks first in both:", ih1)
importance.round(3)
#%% code
fig, axes = plt.subplots(1, 2, figsize=(14, 4.6))
for ax, col, title, xlabel in [
        (axes[0], "forest importance", "Random forest", "Importance (all eight add up to 1)"),
        (axes[1], "logistic coefficient", "Logistic regression", "Coefficient (per standard deviation)")]:
    values = importance[col].sort_values(key=abs)
    ax.barh(values.index, values, height=0.6, color=["#f47230" if v == "Glucose" else "#257de0" for v in values.index])
    for y, v in enumerate(values):
        ax.text(v + (0.012 if v >= 0 else -0.012) * values.abs().max() / 0.5, y, f"{v:.2f}", va="center",
                ha="left" if v >= 0 else "right", fontsize=10, color="#191919")
    ax.set_xlim(-0.16 if values.min() < 0 else 0, values.max() * 1.12)
    ax.axvline(0, color="#c2c2c2", linewidth=1)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.grid(axis="y", visible=False)

plt.tight_layout()
plt.savefig(FIGURES / "feature_importance.png", dpi=150)
plt.show()
#%% md
@@IH1@@
#%% md
## Step 6 — IH2: do high BMI and older age interact?
An **interaction** means the two together raise risk *more* than their separate effects combined. We fit a logistic regression on the training set with all eight variables **plus** a BMI × Age term and look at that term.

This model is for testing a hypothesis, not for prediction, so it is fitted without class weights or a penalty: both would distort the confidence interval. As a check, the same model is fitted on all 768 patients.
#%% code
def interaction_test(X, y):
    X = X.fillna(X_train.median())                       # training medians, as in the saved models
    Z = (X - X.mean()) / X.std()
    Z["BMI x Age"] = Z["BMI"] * Z["Age"]
    fit = sm.Logit(y, sm.add_constant(Z)).fit(disp=0)
    low, high = fit.conf_int().loc["BMI x Age"]
    return {"patients": len(y), "BMI effect": fit.params["BMI"], "Age effect": fit.params["Age"],
            "BMI x Age": fit.params["BMI x Age"], "95% low": low, "95% high": high, "p-value": fit.pvalues["BMI x Age"]}

everyone = pd.concat([train, test])
ih2_table = pd.DataFrame({"training set (the test)": interaction_test(X_train, y_train),
                          "all patients (check)": interaction_test(everyone.drop(columns="Outcome"), everyone["Outcome"])}).T
ih2_table["patients"] = ih2_table["patients"].astype(int)
ih2_table.to_csv(TABLES / "ih2_interaction.csv", index_label="data")

ih2 = bool(ih2_table.iloc[0]["95% low"] > 0)
print("Positive interaction, interval above 0:", ih2)
ih2_table.round(3)
#%% md
@@IH2@@
#%% md
## Step 7 — IH3: is random forest the best model?
We compare the models on the same 2,000 redrawn test sets. If the 95% interval of the difference includes 0, the lead could be luck.
#%% code
rows = []
for other in ["Logistic regression", "Decision tree", "Glucose only"]:
    diff = boot["Random forest", "ROC-AUC"] - boot[other, "ROC-AUC"]
    low, high = interval(diff)
    rows.append({"random forest minus": other, "ROC-AUC difference": results.loc["Random forest", "ROC-AUC"] - results.loc[other, "ROC-AUC"],
                 "95% low": low, "95% high": high, "clear lead": "yes" if low > 0 else "no"})
ih3_table = pd.DataFrame(rows).set_index("random forest minus")
ih3_table.to_csv(TABLES / "ih3_differences.csv")

ih3 = bool((ih3_table.loc[["Logistic regression", "Decision tree"], "95% low"] > 0).all())
print("Highest ROC-AUC:", results.loc[MODELS_3, "ROC-AUC"].idxmax())
print("Random forest clearly beats both other models:", ih3)
ih3_table.round(3)
#%% md
@@IH3@@
#%% md
## Step 8 — Who does the model miss?
For a clinic, the costliest mistake is a diabetic patient the model clears. This compares the diabetic test patients that the best model caught with those it missed.
#%% code
diabetic = X_test[y_test == 1].copy()
diabetic["group"] = np.where(test_risk[BEST][y_test == 1] >= THRESHOLDS[BEST], "caught", "missed")
who = diabetic.groupby("group")[["Glucose", "BMI", "Age", "Pregnancies"]].median().T
who.insert(0, "healthy patients", X_test.loc[y_test == 0, who.index].median())
who.loc["number of patients"] = [int((y_test == 0).sum()), *diabetic["group"].value_counts()[["caught", "missed"]]]
who.round(1)
#%% md
@@MISSED@@
#%% code
summary = {"best_model": BEST, "success": bool(success),
           "test": {name: {k: (int(v) if k in ("missed", "false alarms") else round(float(v), 4)) for k, v in results.loc[name].dropna().items()}
                    for name in results.index},
           "hypotheses": {"IH1": bool(ih1), "IH2": ih2, "IH3": ih3}}
(TABLES / "final_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps({k: summary[k] for k in ("best_model", "success", "hypotheses")}, indent=2))
#%% md
@@FINDINGS@@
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
