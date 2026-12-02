# Abigail Ray || ECON 3916 || Classification: When 90% Accurate Is Worthless

## Objective
I tested whether a logistic regression classifier for loan defaults was useful when only about one applicant in ten defaults, and I picked its decision threshold based on what each type of error costs instead of using the default 0.5.

## Methodology
- I worked with 6,000 simulated loan applications. The default rate was 9.6%, so a rule that approves everyone is 90.4% accurate.
- I split the data 70/30 into training and test sets, stratified on default so both sets had the same default rate.
- I fitted a logistic regression on log income, debt-to-income and number of prior defaults. I used a scikit-learn pipeline that scales the features first.
- I refitted the same model with statsmodels so I could read the coefficients as log-odds and as odds ratios. Then I showed how one odds ratio changes the probability of default by different amounts depending on the starting risk.
- I traced precision, recall and accuracy at six thresholds, from 0.50 down to 0.04.
- I gave each error a dollar cost. A false negative (approving a loan that defaults) costs $12,000, which is 60% of a $20,000 loan. A false positive (declining someone who would have repaid) costs $1,600, which is the 8% interest margin.
- I searched thresholds from 0.010 to 0.600 for the lowest expected cost per applicant. I did this on cross-validated probabilities from the training rows only, and then priced the chosen threshold on the test rows once.
- I compared that threshold with the closed-form threshold, FP cost / (FP cost + FN cost).
- I wrote a function, `precision_recall_at()`, that returns a classifier's precision and recall for any model, any set of rows and any threshold.

## Key Findings
- **Accuracy hid the problem.** At the usual 0.5 threshold, the model was 90.4% accurate, exactly the same as approving everyone. It predicted 0 defaults out of 1,800 test applicants and missed all 172 actual defaulters.
- **The model still learned something.** At a threshold of 0.20, 25.5% of the applicants it declined would have defaulted, compared with a 9.6% base rate. Accuracy could not show this because no applicant's predicted probability reached 0.5.
- **Odds ratios are not probability changes.** One more prior default multiplies the odds of default by 1.63. That raises a 2% risk to 3.2%, a 10% risk to 15.3%, and a 40% risk to 52.0%.
- **The threshold should come from the costs.** The threshold with the lowest cost was 0.121, very close to the closed-form value of 0.118 and far below 0.5. On the test rows it cost $944 per applicant, compared with $1,147 per applicant at 0.5. That means the default threshold costs 21% more.
- **Trade-off at the closed-form threshold.** At 0.118, precision was 0.181 and recall was 0.477. The model catches about half of the defaulters, and roughly one in five applicants it declines would actually have defaulted.
