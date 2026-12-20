P = {
"IMPUTE": """**It does not.** For every model, the two methods score within 0.005 ROC-AUC of each other, far less than the spread between folds (0.03 to 0.07).

**Decision: use median imputation** for all three models. It performs the same, is simpler to explain, and is easier to use in a clinic.""",
"COMPARE": """- **Logistic regression (0.838) and random forest (0.839) are tied on ROC-AUC.** The 0.001 difference means nothing when the score moves by 0.03 to 0.05 from fold to fold. IH3 predicted a clear win for random forest, and so far there is no sign of one.
- **Both beat the glucose-only model (0.79).** The other seven variables add about 0.05.
- **The decision tree has the highest recall (0.82) but the lowest ROC-AUC (0.78).** It gets that recall by flagging many more people: only 55% of its alarms are right.
- **Recall is close to the 0.70 target.** The black lines for logistic regression and random forest cross it, so at the default threshold the test result could land on either side. Step 7 deals with this.""",
"OVERFIT": """- With no depth limit, the tree scores a perfect 1.00 on patients it has seen and only **0.63** on new ones: it memorised them. Depth **3** is best on new patients.
- Random forest also has a noticeable gap (0.96 vs 0.84), which is normal for forests. What matters is the validation score, and that is as good as any model here.
- Logistic regression barely overfits (gap 0.01).""",
"TREE": """Yes. The first question is **glucose** (at or below 132.5), as IH1 expects, followed by **age** and **BMI**. One split falls at BMI 29.95, almost exactly the obesity cut-off of 30 used in IH2, and the tree found it by itself.

The numbers in `value` are weighted so that both groups count equally. That is why the top box shows 0.5 / 0.5 and not 0.65 / 0.35.""",
"THRESH": """For random forest, moving the threshold from 0.50 to **0.44** catches **14 more** diabetic patients in the training set (36 missed instead of 50), at the cost of **17 more** false alarms. A false alarm leads to a confirmatory blood test, while a missed patient goes untreated, so the trade is worth it. For logistic regression the threshold is **0.43**: 17 more caught, 34 more false alarms.

The decision tree hardly moves, because a tree of depth 3 can only give eight different scores.

These thresholds are now **fixed**. Notebook 4 judges the models with them, and also shows the results at 0.50 for comparison.""",
"RQ2": """**A little.** Cleaning raises ROC-AUC by about **0.014** for logistic regression (in 5 of 5 folds) and **0.013** for random forest (4 of 5 folds), and their recall by about 0.016. The decision tree does not benefit (change of -0.006).

Why so small? A likely reason is that the variable most affected, Insulin, is also linked to Glucose, which has only 5 missing values, so the models can do without it. Tree-based models can also separate the zeros from the real readings with a single split.

Cleaning is still the right choice: the gain is consistent for the two best models, and a model trained on patients with "zero blood pressure" would be hard to defend to a clinician. Notebook 4 repeats this comparison on the test set for the best model.""",
"CHECK": """## Checkpoint
*Is the model robust enough to solve the problem, or has the approach clearly failed?*

**Robust enough to go to the final test.** In cross-validation, logistic regression and random forest are both above the ROC-AUC target (0.84 vs 0.80), and with the chosen thresholds both reach a recall of about 0.80, against a target of 0.70.

| Question from Unit 2 | Answer so far |
|---|---|
| Does it perform well on new data? | Yes in cross-validation. The test set decides in Phase 5. |
| Do its outputs make clinical sense? | Yes. The tree asks about glucose first, then age and BMI. |
| Does it avoid intolerable mistakes? | Better with the lower threshold: random forest misses 36 of 187 diabetic patients instead of 50. |

**Decisions now fixed:** median imputation, the model settings, and the thresholds.

**Be honest about two things in the report:**
- The cross-validation scores are slightly optimistic, because the same folds were used to choose the settings and thresholds.
- Notebook 2 explored all 768 patients, including those now in the test set. No variable was dropped because of it, so the effect should be small.

**Next:** Notebook 4, Phase 5: open the test set **once**, then accept or reject IH1, IH2 and IH3.""",
}
