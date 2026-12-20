# CEC427 — Diabetes Risk Project — Working Guide (Python + Jupyter)
Project folder: `E:\School\CEC427-Diabetes-Project\`
Approved proposal: `reports\proposal\CEC427_Project_Proposal_Suh_Blane_Diabetes_DALC.docx`
Live tracker (tick tasks here): https://claude.ai/artifact/CHejxzbfZ6W7DJzgTFFuL4
(`project-tracker.html` in the project folder is a read-only backup copy of it.)

The project is done in **Python in Jupyter Notebook** (same as the class labs), one notebook per
DALC phase. Section numbers below (§) point to the approved proposal.

## Folder layout (the analytic sandbox, §5.1)
| Path | What it is |
|---|---|
| `Open in Jupyter.bat` | Double-click to open Jupyter with this folder as its home |
| `project-tracker.html` | Backup copy of the live tracker |
| `data/raw/diabetes.csv` | Raw dataset, 768 rows x 9 columns. **Never edit this file.** |
| `data/processed/` | `diabetes_recoded.csv` (zeros → NaN, for Phase 4) and `diabetes_clean.csv` (median-filled, for Phase 3) |
| `notebooks/` | One notebook per DALC phase — this is where you work |
| `outputs/figures/` | Charts the notebooks save |
| `outputs/tables/` | Result tables saved as CSV |
| `outputs/models/` | Trained models and fixed thresholds, read by notebook 04 |
| `docs/DEFENCE_QUESTIONS.md` | Questions to prepare before the presentation |
| `screenshots/` | Screenshots of notebook outputs for the report |
| `reports/proposal/` | Approved proposal; earlier versions in `drafts/` |
| `reports/final/` | Final report and exported notebooks |
| `presentations/` | Sponsor and analyst presentations (Phase 6) |
| `archive/r-version/` | Early R scripts and chart, reference only |

## How to open and run
1. Double-click **`Open in Jupyter.bat`** in the project folder. Jupyter opens in your browser
   already inside the project. (Opening Jupyter from the Start menu starts in `C:\Users\suhbl`,
   which can't reach drive E:.)
2. Open `notebooks/` and pick a notebook. Top-right should say **Python 3**.
3. Run cells top to bottom with **Shift+Enter**. To start clean: Kernel → Restart & Run All.
4. When finished, close the browser tab and the black command window.

Keep notebooks inside `notebooks/` — they find the data with `Path.cwd().parent / "data"`.

---

## Notebook plan — one per DALC phase
| Notebook | DALC phase | What it does | Status |
|---|---|---|---|
| `01_data_preparation.ipynb` | Phase 2 (§5) | Sandbox, ETLT, learning about the data, recode zeros → NaN, median vs iterative imputation, before/after charts | **Ready** |
| `02_model_planning.ipynb` | Phase 3 (§6) | Boxplots by Outcome, single-variable AUC ranking (IH1), correlation heatmap, IH2 (BMI × age groups), variable + model selection | **Ready** |
| `03_model_building.ipynb` | Phase 4 (§7) | Stratified 70/30 split, 3 models with 5-fold CV and class weights, standardising for logistic regression, glucose-only baseline, decision threshold, uncleaned-data run (RQ2). Takes about 80 seconds | **Ready** |
| `04_communicate_results.ipynb` | Phase 5 (§8) | Test-set precision/recall/F1/ROC-AUC, confusion matrices, ROC curves, test IH1–IH3, RQ2 on the test set | **Ready** |
| Deliverables | Phase 6 (§9) | Export notebooks (File → Save and Export Notebook As → HTML), sponsor + analyst presentations, technical spec | Next |

Phase 1 (Discovery) is the proposal itself.

## Timeline (§10)
| Week | Phase |
|---|---|
| 1 | Discovery — done |
| 2–3 | Data Preparation — notebook 01 |
| 4 | Model Planning — notebook 02 (built 7 Dec) |
| 5–6 | Model Building — notebook 03 (built 12 Dec) |
| 7 | Communicate Results — notebook 04 (built 13 Dec) |
| 8 | Operationalise — deliverables |

---

## What we are testing
**Success (§4.8):** best model reaches **recall ≥ 0.70** and **ROC-AUC ≥ 0.80** on the test set, and every IH
can be clearly accepted or rejected.
**Failure:** no model beats "always predict no diabetes" (65% accuracy, zero recall), or recall stays below 0.60.
On the ~231-patient test set (~81 diabetic), passing means catching **at least 57** diabetic patients.

- **RQ1:** Which clinical variables are the strongest predictors?
- **RQ2:** How much does fixing the disguised zeros change model performance?
- **RQ3:** Which model best balances recall and precision?
- **IH1:** Glucose is the single strongest predictor.
- **IH2:** High BMI + older age together raise risk more than each alone (interaction).
- **IH3:** Random forest beats logistic regression and a single decision tree.

## Key facts from Phase 2 (for the report)
- Disguised zeros: Insulin 374 (48.7%), SkinThickness 227 (29.6%), BloodPressure 35, BMI 11, Glucose 5.
- Classes: 500 no diabetes (65.1%), 268 diabetes (34.9%).
- Median imputation shrinks Insulin's spread (std 118.8 → 86.4); iterative imputation keeps more of it (97.3).
- Iterative imputation needs `min_value`, otherwise it can produce impossible negative Insulin values.

## Key facts from Phase 3 (for the report)
- Explored on `diabetes_recoded.csv` (real measurements only), not the median-filled file, which would pull the two groups together.
- Each variable on its own (ROC-AUC): Glucose 0.79, Insulin 0.73 (only 394 patients), BMI 0.69, Age 0.69, SkinThickness 0.66,
  Pregnancies 0.62, BloodPressure 0.61, Pedigree 0.61. **IH1 looks supported.**
- Strongest correlations: BMI–SkinThickness 0.65, Glucose–Insulin 0.58, Age–Pregnancies 0.54. None ≥ 0.8, so **all 8 variables kept**.
- IH2 diabetes rates: neither 11%, age ≥ 40 only 34% (n = 64), BMI ≥ 30 only 40%, both 60%. If the effects simply added up: 64%.
  Riskier together, but no sign of an interaction yet. **IH2 looked partly supported here; the formal test in Phase 5 rejected it.**
- Plan refinements for Phase 4: standardise variables for logistic regression; add a glucose-only baseline (glucose alone is already 0.79).

## Key facts from Phase 4 (for the report)
All from 5-fold cross-validation on the 537 training patients. No test patient was used.
- ROC-AUC: random forest 0.839, logistic regression 0.838 (a tie), glucose only 0.789, decision tree 0.780.
- Best settings: logistic regression C = 0.1; decision tree max_depth = 3; random forest max_depth = 5 with 300 trees.
- Median and iterative imputation perform the same, so **median** is used.
- Thresholds (highest one with recall of at least 0.80): logistic regression 0.43, decision tree 0.51, random forest 0.44.
  Random forest then misses 36 of 187 diabetic patients instead of 50, for 17 more false alarms.
- **RQ2:** cleaning raises ROC-AUC by about 0.01 for the two best models, and does not help the decision tree.

## Key facts from Phase 5 (for the report)
Measured **once** on the 231 test patients (81 diabetic). No model, setting or cut-off may be changed after this.
- **Success criteria met.** Random forest: recall 0.83 (95% interval 0.74 to 0.91), ROC-AUC 0.84 (0.78 to 0.89), precision 0.61, F1 0.71.
  It catches 67 of 81 diabetic patients, misses 14 and raises 42 false alarms.
- Logistic regression: recall 0.78, ROC-AUC 0.84. Decision tree: 0.79 and 0.79. Glucose only: 0.65 and 0.80.
- **IH1 accepted:** glucose ranks first in both models (importance 0.33, odds ratio 2.6); BMI is second.
- **IH2 rejected:** BMI × Age term 0.06, 95% interval -0.19 to 0.30, p = 0.65.
- **IH3 rejected:** random forest ties with logistic regression (0.837 each) and clearly beats only the decision tree.
- **RQ2:** cleaning made no measurable difference on the test set (-0.005 and 0.000), although cross-validation showed about +0.01.
- The 14 missed patients are younger (median 27.5) with only slightly raised glucose (120).

---

## Troubleshooting
- **NameError: name 'df' is not defined** → a cell above was not run. Kernel → Restart & Run All.
- **FileNotFoundError** → the notebook was moved out of `notebooks/`, or a data file was renamed.
- **Charts in notebook 02 are empty or it can't find a file** → run notebook 01 first; notebook 02 reads its output.
- **ModuleNotFoundError** → open *Anaconda Prompt* and run `pip install <name>`, then restart the kernel.
- **Can't see drive E: in Jupyter** → you opened Jupyter from the Start menu; use `Open in Jupyter.bat`.
- **Cell shows `[*]` for a long time** → still running, or stuck: Kernel → Interrupt, then Restart.
