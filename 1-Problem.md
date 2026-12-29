# Problem Framing: Credit Card Default Prediction

## The Business Problem
A financial institution wants to identify customers who are likely to default on their next credit card payment so it can intervene proactively and reduce financial losses.

## Who Would Use the Model?
The model is intended for:
- **Risk & Credit Decision Makers:** To adjust credit limits, set risk policies, and manage portfolio exposure.
- **Customer Service & Collections Teams:** To prioritize proactive outreach, payment reminders, and restructuring offers for high-risk accounts.
- **Card Issuance & Underwriting Departments:** To inform credit approval and limit-setting decisions for applicants and existing cardholders.

## What Decision or Investigation Could the Model Support?
The model supports early-warning risk interventions before a missed payment occurs, including:
- Triggering automated or personalized payment reminders ahead of the due date.
- Offering flexible repayment plans or temporary hardship assistance to at-risk customers.
- Freezing or reducing credit limits to prevent further balance accumulation on high-risk accounts.
- Prioritizing accounts for manual review by credit risk analysts.

## What Information Is Available When Making the Prediction?
At prediction time, the model uses 23 customer and historical billing features collected prior to the target billing cycle:
- **Account & Demographic Profile:** Credit limit balance (`LIMIT_BAL`), gender (`SEX`), education level (`EDUCATION`), marital status (`MARRIAGE`), and age (`AGE`).
- **6-Month Repayment Status History (`PAY_0` to `PAY_6`):** Monthly payment status from April to September (e.g., paid in full, revolving credit, or 1–8+ months delayed).
- **6-Month Bill Statement Amounts (`BILL_AMT1` to `BILL_AMT6`):** Monthly billed balances across the prior six months.
- **6-Month Previous Payment Amounts (`PAY_AMT1` to `PAY_AMT6`):** Actual dollar amounts paid toward previous statements across the prior six months.

*Note: Post-outcome information from the target month itself is excluded to prevent data leakage.*

## What Exactly Counts as Default?
Default is defined as a binary target (`default payment next month`):
- **`1` (Default):** The customer fails to make the required minimum payment on their credit card statement in the following month (October, following the April–September observation window).
- **`0` (No Default):** The customer makes at least the required minimum payment on time (including paying in full or revolving the remaining balance).

## What Are the Consequences of a False Prediction?
Because credit default data is imbalanced (~77.9% non-default vs. ~22.1% default), the two types of prediction errors carry distinct business costs:
- **False Negative (Predicting `0` when the customer actually defaults `1`):** The institution misses an at-risk customer, takes no preventive action, and absorbs direct financial loss from unpaid debt and collection costs. This is typically the costlier error.
- **False Positive (Predicting `1` when the customer would not have defaulted `0`):** A reliable customer is flagged as high-risk, leading to unnecessary outreach, operational review overhead, or overly restrictive credit limit reductions that can harm customer satisfaction and retention.

## The Intended Output
A calibrated probability score between `0` and `1` representing the model's estimated likelihood that a customer will default on their next credit card payment, paired with a configurable decision threshold to classify accounts for action.

## Assumptions
- **Probabilistic Risk, Not Certainty:** The model's output represents an estimated probability of default based on historical patterns rather than a guarantee of future behavior.
- **Historical Stability:** Customer repayment behaviors and macroeconomic conditions remain reasonably consistent between the historical training period and deployment.
- **Actionability:** Early identification allows the institution enough lead time to intervene before the next payment due date passes.

## Metrics to Be Used
- **Precision:** Measures the reliability of default alerts (out of all customers flagged as high-risk, what proportion actually defaults), helping control false-positive operational costs and customer friction.
- **Recall:** Measures risk coverage (out of all customers who actually default, what proportion the model successfully catches), directly addressing the high cost of missed defaults.
- **PR-AUC (Precision-Recall Area Under the Curve):** Evaluates the trade-off between Precision and Recall across all probability thresholds, making it ideal for imbalanced datasets where accuracy can be misleading (paired with **F1-Score** and **ROC-AUC** as supporting diagnostics).
