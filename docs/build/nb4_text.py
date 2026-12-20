P = {
"RESULTS": """**Random forest** does best at its cut-off: it catches **67 of the 81** diabetic patients (recall **0.83**), misses 14 and raises 42 false alarms. Of the 109 patients it flags, 67 really are diabetic (precision **0.61**), so about 6 alarms in 10 are right.

Logistic regression misses 18 and the decision tree 17, with almost the same number of false alarms (43 and 42). Using glucose alone misses 28.

**RQ3, which model gives the best trade-off between recall and false alarms?** Random forest, with the highest recall and F1-score (0.71). Its lead is only 3 to 4 patients, so it is a narrow one. Step 7 tests whether the lead in ROC-AUC is real.""",
"CURVES": """A curve closer to the top-left corner is better.
- **Random forest and logistic regression overlap almost everywhere**, both with AUC **0.84**.
- The **decision tree** (0.79) is below them on the right-hand side. It has straight lines because a tree of depth 3 gives only a few different risk scores.
- **Glucose alone** already reaches 0.80, which shows how much of the signal comes from one variable.""",
"CRITERIA": """**The project meets its success criteria.** Random forest reaches recall **0.83** (target 0.70) and ROC-AUC **0.84** (target 0.80) on patients it had never seen. The failure criteria do not apply: recall is far above 0.60, and all three models beat always predicting "no diabetes".

How sure are we?
- **Recall:** the whole 95% interval (0.74 to 0.91) is above the 0.70 target, so this result is solid.
- **ROC-AUC:** the interval (0.78 to 0.89) starts just below 0.80. The target is reached, but a different group of patients could score slightly under it.
- The test scores are close to the training scores from notebook 3 (ROC-AUC 0.837 against 0.839), so the model did **not** overfit, and the caution in notebook 3 about optimistic scores made little difference.

Logistic regression also meets both targets. The decision tree reaches the recall target but not ROC-AUC (0.79).""",
"RQ2": """**On the test set, cleaning made no measurable difference.** For random forest the ROC-AUC changes by -0.005 and the same number of patients are missed (14). For logistic regression the ROC-AUC does not change, and the uncleaned version even misses 3 fewer patients at this cut-off. Both 95% intervals include 0.

In notebook 3, cleaning helped a little (about +0.013) in cross-validation. The test set does not confirm it, so the honest **answer to RQ2** is: leaving the disguised zeros in has **little or no effect** on these models.

A likely reason is that most of the zeros are in Insulin and SkinThickness, which matter much less to the models than Glucose, and Glucose has only 5. Cleaning is still right: a BMI of 0 is impossible, and leaving it in would make averages, charts and coefficients misleading.""",
"IH1": """**IH1 is accepted.** Glucose ranks first in both models by a wide margin: importance **0.33** against 0.18 for BMI, and the largest coefficient (0.97). One standard deviation more glucose multiplies the odds of diabetes by about **2.6**. The shuffling check agrees: without glucose the ROC-AUC drops by 0.10, about twice the drop for BMI.

**RQ1, the strongest predictors:** glucose first, then BMI. Age comes third for the forest, but Pregnancies comes third for logistic regression. The two are correlated (0.54 in notebook 2), so each model shares the credit between them differently. Blood pressure adds almost nothing.

These numbers show what the models **use** to predict. They do not prove that a variable **causes** diabetes.""",
"IH2": """**IH2 is rejected.** The BMI × Age term is small (0.06) and its 95% interval runs from -0.19 to 0.30, so it includes 0 (p = 0.65). Using all 768 patients gives the same answer (p = 0.40).

This agrees with notebook 2, where patients with both risk factors had the highest diabetes rate (60%), but no higher than the 64% expected from adding the two effects. So older patients with a high BMI **are** at the highest risk, but there is **no extra risk** beyond the two separate effects.

The interval is fairly wide, so a small interaction cannot be ruled out. It would take more patients to find one.""",
"IH3": """**IH3 is rejected.** Random forest clearly beats the single decision tree (by 0.045, interval 0.013 to 0.080), but **not** logistic regression: the two are tied on ROC-AUC (0.837 each), and the interval runs from -0.021 to 0.021.

This matches IH2. Random forest has an advantage when variables interact or have bent relationships with the outcome. Here we found no clear interaction, so a simple model does just as well.

**Which one to use?** Random forest was named as the best model before the test and missed the fewest patients, so it stays our main model. Logistic regression is a serious alternative for a clinic, because each prediction can be explained from its coefficients.""",
"MISSED": """The 14 missed patients look more like healthy patients: their median glucose is **120** (caught: 146.5, healthy: 105), and they are much younger (27.5 against 38). In practice, the model is weakest for **younger patients with only slightly raised glucose**. A clinic should not treat "not flagged" as "healthy". With only 14 patients, this is a hint and not a firm result.""",
"FINDINGS": """## Step 9 — Findings, caveats and future work
### Key findings
1. **The project succeeded:** random forest catches 83% of diabetic patients in the test set with ROC-AUC 0.84, above both targets.
2. **Glucose is the strongest predictor**, followed by BMI (IH1 accepted, RQ1).
3. **High BMI and older age add up but do not interact** (IH2 rejected).
4. **Random forest and logistic regression are equally good** at ranking patients, and both score higher than the decision tree (IH3 rejected, RQ3).
5. **Disguised zeros had little or no effect** on prediction (RQ2).

| Hypothesis | Decision | Main evidence |
|---|---|---|
| IH1 Glucose is the strongest predictor | **Accepted** | First in both models (importance 0.33, odds ratio 2.6) |
| IH2 High BMI and older age interact | **Rejected** | Interaction 0.06, interval -0.19 to 0.30 |
| IH3 Random forest is the best model | **Rejected** | Tied with logistic regression (0.837 each) |

### Caveats and limitations
- **A narrow group of patients:** all are women aged 21 or over of Pima Indian heritage. The model must be checked on Cameroonian patients before any clinical use.
- **A small test set:** with 81 diabetic patients, each one moves recall by more than 0.01.
- **Glucose comes from a 2-hour tolerance test**, which not every clinic does routinely and which is closely related to how diabetes is diagnosed. The model may do worse with a simpler glucose test.
- **Many missing values:** 49% of Insulin and 30% of SkinThickness were filled in.
- **Notebook 2 explored all 768 patients**, including those now in the test set. That shaped two decisions, keeping all eight variables and adding the glucose-only baseline, but no model setting or cut-off.
- **False alarms:** about 4 alarms in 10 are wrong, so the model can only suggest a confirmatory test, never a diagnosis.
- **The risk score is not a percentage chance.** The class weights push the scores up, so 0.44 does not mean a 44% chance of diabetes.

### Future work
- Collect data from local clinics and test the model on it.
- Add measurements such as HbA1c, waist size and physical activity.
- Try a short version with only glucose, BMI and age, which is easier to use in a clinic.
- Correct the scores so that they can be read as real probabilities (calibration).""",
"CHECK": """## Checkpoint
*Did the project succeed or fail against the criteria set in Discovery?*

**It succeeded.** The best model reached recall 0.83 (target 0.70) and ROC-AUC 0.84 (target 0.80) on unseen patients, and each hypothesis was clearly accepted or rejected, as the proposal required. Two of the three were rejected, which is a valid result: the simple model is as good as the complex one.

Saved: `confusion_matrices.png`, `roc_curves_test.png` and `feature_importance.png` in `outputs/figures/`, and the result tables in `outputs/tables/`.

**The test set has now been used.** From here on, no model, setting or cut-off may be changed because of these results.

**Next:** Phase 6, Operationalise: exported notebooks, the sponsor and analyst presentations, the technical specification, the pilot outline and the final report.""",
}
