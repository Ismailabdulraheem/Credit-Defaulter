# Conclusion & Key Takeaways

## Project Summary
In this project, we developed an end-to-end machine learning workflow to predict next-month credit card default risk using the UCI Credit Card Default dataset (`30,000` records, `23` predictors, and a `22.12%` default rate) [cite: 1]. Beginning with exploratory data analysis and a stratified 80/20 train-test split (`24,000` training / `6,000` test records), we established a majority-class baseline, constructed a leak-free preprocessing pipeline, evaluated linear and tree-based models via stratified 5-fold cross-validation, and analyzed Precision-Recall trade-offs for downstream deployment [cite: 1].

## Key Findings & Results
- **Stratified Splitting Preserved Class Balance:** Comparing random vs. stratified 80/20 splits showed that random sampling introduced a `-4.61%` relative error in the minority default class (`21.10%` vs. `22.12%`), whereas stratified splitting preserved the exact target distribution (`22.12%`, `-0.02%` relative error) [cite: 1].
- **Repayment History & Credit Limits Drive Default Risk:** Exploratory analysis confirmed zero missing values across all 24 columns, with strong right-skew and outliers across credit limits, bill statements, and payment amounts [cite: 1]. Default rates remain low for customers who pay in full or revolve credit (`PAY_0` in `{-2, -1, 0}`), but jump sharply once payments are delayed by **2 or more months** (`PAY_0 >= 2`), while defaulters also carry noticeably lower median credit limits (`LIMIT_BAL`) than non-defaulters [cite: 1].
- **Overcoming the Class Imbalance Trap:** Because non-defaulters represent `77.88%` of customers, a naive majority-class Dummy Classifier achieves `77.88%` accuracy while catching **0%** of actual defaulters (`Recall = 0.0000`, `ROC-AUC = 0.5000`, `PR-AUC baseline = 0.221`) [cite: 1, 2]. Introducing `class_weight='balanced'` shifted models toward catching high-risk accounts [cite: 1, 2].
- **Stratified 5-Fold Cross-Validation Results:** Tree-based ensembles outperformed linear models by capturing non-linear repayment thresholds and feature interactions [cite: 1, 2]:

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Dummy Classifier (Majority-Class Baseline)** | 0.7788 | 0.0000 | 0.0000 | 0.0000 | 0.5000 |
| **Logistic Regression (Default)** | 0.8057 | 0.6721 | 0.2373 | 0.3505 | 0.7473 |
| **Logistic Regression (Balanced)** | 0.7238 | 0.4189 | 0.6419 | 0.5070 | 0.7495 |
| **Random Forest (Balanced — Selected Model)** | **0.7789** | **0.5003** | **0.5943** | **0.5432** | **0.7780** |
| **Histogram Gradient Boosting (Balanced)** | 0.7603 | 0.4686 | 0.6237 | 0.5351 | 0.7781 |

- **Precision-Recall & Confusion Matrix Insights:** Out-of-fold evaluation of the Balanced Random Forest (`1,000` trees, `max_depth=10`) achieved a **PR-AUC (Average Precision) of `0.55`** (more than `2.4×` the `0.221` dummy baseline) [cite: 1]. At the default `0.50` threshold, it correctly identified `3,155` of `5,309` defaulters (`59.4%` recall) with `3,151` false positives, while Precision-Recall curve analysis showed that tuning the decision threshold to **`0.53`** pushes peak **F1-Score to `0.546`** [cite: 1].
- **Leak-Free Pipeline Architecture:** Wrapping custom rare-category consolidation (`CategoryCleaner` grouping undocumented `EDUCATION` codes `{0, 5, 6} -> 4` and `MARRIAGE` `{3 -> 4}`), one-hot encoding (`OneHotEncoder`), and distribution-aware scaling (`RobustScaler` for ordinal repayment statuses and Yeo-Johnson `PowerTransformer` for skewed monetary amounts with negative bill balances) inside a single scikit-learn `Pipeline` prevented data leakage across CV folds and prepared the model for clean serialization [cite: 1, 2].

## Limitations & Future Improvements
- **Holdout Test-Set Verification & Serialization:** Complete the final one-time evaluation on the held-out `X_test` set (`6,000` records) using the tuned `0.53` decision threshold, and serialize the fitted `Pipeline` with `joblib` alongside input schema and type validation for inference [cite: 1, 2].
- **Domain Feature Engineering:** Engineer behavioral ratios—such as credit utilization (`BILL_AMT1 / LIMIT_BAL`), payment-to-bill ratios (`PAY_AMT1 / BILL_AMT2`), and total months delayed—to give linear and tree models stronger signals on repayment trajectory [cite: 2].
- **Cost-Sensitive Threshold Calibration:** Align the probability cutoff with the financial institution's relative cost of missed defaults (false negatives) versus unnecessary customer outreach (false positives) rather than optimizing F1 alone [cite: 2].
- **Deployment & Drift Monitoring:** Expose the serialized pipeline via a lightweight REST API (e.g., FastAPI) and monitor incoming repayment statuses and statement distributions for data drift over time [cite: 2].
