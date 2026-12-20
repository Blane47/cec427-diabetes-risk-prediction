# Questions to prepare before presenting to Mr. Kometa

Saved for later. Answer each in one or two sentences, in your own words.

## Notebook 1: Data preparation
1. Why is a 0 in Insulin or BMI treated as missing, but a 0 in Pregnancies isn't?
   *Your answer:*

2. Why can a model be 65% accurate and still be useless here?
   *Your answer:*

3. Why use the median instead of the mean to fill the gaps?
   (Hint: in the Step 3 table, observed Insulin has a mean of 155.5 but a median of 125.)
   *Your answer:*

4. What does filling 374 Insulin gaps with the same number do to the data?
   (Hint: look at the `std` row, 118.8 against 86.4.)
   *Your answer:*

## Notebook 2: Model planning
5. Why were all eight variables kept, even though some are correlated?
   *Your answer:*

6. Patients with a high BMI who are 40 or older have the highest diabetes rate (60%). Why is that not enough to prove an interaction?
   *Your answer:*

## Notebook 3: Model building
7. Why were the gaps filled using the training patients only?
   *Your answer:*

8. Why is the cut-off 0.44 and not 0.50, and why was it fixed before opening the test set?
   *Your answer:*

## Notebook 4: Results
9. Two of your three hypotheses were rejected. Why is the project still a success?
   *Your answer:*

10. If logistic regression ties with random forest, which would you give to a clinic, and why?
    *Your answer:*

11. Can this model be used in a Cameroonian clinic tomorrow? Why not?
    *Your answer:*
