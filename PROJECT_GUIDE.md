# Online Retail II – ML Project Guide (corrected version)

## How to run
```
pip install pandas numpy scikit-learn matplotlib seaborn joblib openpyxl streamlit
# put online_retail_II.xlsx in this folder
jupyter notebook Online_Retail_ML.ipynb     # Run All (~2 min) – creates ./models
streamlit run app.py
```
Files: `cleaning.py` (cleaning + cancellation netting) · `features.py` (point-in-time features) · `market_basket.py` (Apriori) · notebook · app.

## One-minute story
We analysed 2 years of a UK gift retailer's transactions (5,851 identified customers, 36,601 invoices, £17.0M). We (1) segmented customers with RFM + K-Means, (2) mined product bundles with Apriori, (3) predicted which customers will not buy in the next 90 days, and (4) forecast how much returning customers will spend. **Headline:** 20% of customers (VIP Wholesalers) generate 74% of revenue.

## Final results (all from the notebook)
| Task | Honest result on an unseen *later* time window | Baseline |
|---|---|---|
| Churn (next 90 days) | **Calibrated** (Platt, grouped out-of-fold) with the threshold **0.615** chosen on validation: Accuracy **0.729**, AUC **0.802**, F1 0.786, recall 0.88, precision 0.71. Uncalibrated @0.5: accuracy 0.714, recall 0.93, precision 0.68. Same-window 5-fold CV (uncalibrated base model, ranking check): accuracy 0.741 ± 0.010, AUC 0.802 ± 0.006 | Majority class 0.565 acc · Recency-only 0.679 acc / 0.763 AUC |
| Spend next 90 days (buyers only) | R² **0.48**, MAE 0.61 in log space ≈ ×1.8 typical error (Random Forest) | Predict-the-mean R² ≈ 0 |
| Segments | 4 clusters, stable (ARI ≥ 0.99 across seeds) | – |
| Bundles | 253 rules (118 one-item, 135 two-item antecedents), max lift 14.3, from all 36,601 invoices | – |

Segments: VIP Wholesalers 20.1% of customers → 73.6% revenue · At-Risk Regulars 25.2% → 16.5% · Active Occasional 21.2% → 6.3% · Lost / One-time 33.6% → 3.7%.

Actual 90-day churn rate by segment **as of the prediction cutoff** (test snapshot only): VIP Wholesalers 15% · Active Occasional 43% · At-Risk Regulars 54% · Lost / One-time 80%. These are computed from pre-cutoff RFM, so a segment never encodes the outcome.

## What was wrong in the first version (know this – an evaluator may ask why numbers changed)
1. **Churn leakage.** Label = "no purchase in last 90 days" was computed from the same data as the features. `Tenure` (last − first purchase) + `Cohort_Year/Month` (first purchase) reveal the last purchase date = the label. Those 3 features alone gave 98.3% accuracy / AUC 0.999. A leak-free test gave ~0.71–0.74.
2. **Spend R² 0.97 was arithmetic** (spend = quantity × price and both were features; two features alone gave 0.96). A real forecast gives R² ≈ 0.3–0.5.
3. **Cancelled £168k order** (80,995 units, cancelled 12 minutes later) was kept while its cancellation was dropped. Now netted.
4. Basket analysis used only the first 8,000 invoices (no Christmas) and inflated support. Now all invoices.
5. k=4 was described as optimal; validity metrics favour k=2. Now stated openly.
6. Model was chosen on the test set. Now chosen on a validation window.
7. App used invented inputs and hard-coded benchmark tables. Now reads saved results.

Also fixed after the first submission: churn scores are now **Platt-calibrated** on 4-fold out-of-fold predictions (folds grouped by Customer ID), and the decision threshold is chosen on validation (`match churn rate`) instead of an arbitrary 0.5. Calibration is monotonic, so AUC is unchanged. The test window's lower churn rate (56.5% vs 62.7% in training) is a **base-rate shift** that no calibrator can know in advance — probabilities calibrated to training still run a little high there. That is stated as a limitation, not hidden.

## Method in plain words
* **Cleaning:** drop rows without Customer ID (22.8%), net each cancellation against its original purchase, drop non-positive qty/price.
* **Churn design:** pick a cutoff date T. Features use only invoices before T. Label = no invoice in the following 90 days. Train on 4 earlier cutoffs, choose the model on the newest training window, test once on the final window (11 Sep–9 Dec 2011).
* **Calibration / threshold:** Platt scaling on 4-fold out-of-fold scores (folds grouped by Customer ID); the threshold is chosen on validation by matching the expected churn rate, then frozen before the test window.
* **Features:** recency, frequency, monetary, gap statistics, recency relative to the customer's own rhythm (`RecencyToGap`), orders in last 30/90/180 days, order trend, spend last 90 days, age, single-order flag, UK flag. Top drivers: Recency and RecencyToGap.
* **Spend model:** same features, target log(1+spend in next 90 days) for customers who buy.
* **K-Means:** log1p of R, F, M → StandardScaler → k=4 (business choice), names assigned by ranking cluster profiles. In the churn tab each customer is labelled with their RFM **as of the prediction cutoff**, never their end-of-period segment, so the segment shown next to a prediction uses no post-cutoff information.
* **Apriori:** top 60 products, support ≥ 1%, itemsets ≤ 3, rules with confidence ≥ 30% and lift ≥ 1.5.

## Likely questions and straight answers
**Why is accuracy only ~0.73?** Predicting future behaviour from purchase history is hard; AUC 0.80 is a good result for behavioural churn. Higher numbers (0.95+) only appear when features overlap the label period, which we tested and removed. We report baselines so the gain is visible (+16 points over majority class, +5 over recency alone).

**Why does it flag ~70% of customers (recall 0.88, precision 0.71)?** Training windows had a 63% churn rate and the test window 56%, and at AUC 0.80 catching 90% of churners means flagging ~78% of customers. We chose the threshold on validation by matching the expected churn rate (0.615), which flags 70% and gives the best accuracy. If the campaign is cheap, lower the threshold; if it is expensive, raise it. The full threshold table is in the app's Model report.

**What is churn here?** No purchase in the next 90 days. Median gap between orders is ~25 days and only ~17% of gaps exceed 90 days, so 90 is conservative; but ~40% of customers silent for 90+ days later returned, so it means "dormant".

**Why not accuracy only?** Use precision/recall/F1/AUC and the confusion matrix too; classes are ~57/43.

**Why k=4 when the metrics say k=2?** k=2 only separates "good vs bad". k=4 gives four actions (protect VIPs, win back at-risk regulars, nurture occasional, don't overspend on lost). Stability is high (ARI ≥ 0.99). It is a business choice.

**Why log-transform?** R, F, M are right-skewed; K-Means uses Euclidean distance and would be dominated by outliers.

**Support / confidence / lift?** P(A∩B), P(B|A), P(B|A)/P(B). Lift > 1 means positive association. Lift is symmetric; confidence is not.

**Is the spend model useful?** For ranking customers by expected value, yes; for exact forecasts, no (typical error ×1.8; 80% band ×0.48–×3.0).

**How did you avoid overfitting?** Time-based split (train on past, test on future), model chosen on a separate validation window, test set touched once, **calibration and threshold chosen on validation only**, baselines, repeated CV, no single feature with AUC above 0.77.

**What are the limitations?** Two years, one retailer, 83% UK, many wholesalers, 23% rows without customer ID excluded, revenue ≠ profit, one year of seasonality only, partial returns not netted, 25,921 duplicate rows kept. The test window churned at 56.5% vs 62.7% in training, so even calibrated probabilities still run a little high there; with two years we cannot estimate the deployment base rate reliably.

**Why calibrate if AUC does not change?** AUC only measures ranking. Calibration makes the number meaningful ("of customers scored 70%, about 70% churned") and lets us choose a defensible threshold. On validation the Brier is 0.175 raw vs 0.176 calibrated — the tree scores were already close to calibrated, so the big win is not the rescaling. The test window's lower base rate is why test Brier does not improve (0.192 vs 0.191). The actionable part is the explicit validation-chosen threshold, not the calibration itself.

**Business value?** Protect VIPs (20% of customers, 74% of revenue); use bundle rules for recommendations; cap win-back spend on Lost / One-time (3.7% of revenue); target At-Risk Regulars (16.5% of revenue, 226 days since last purchase).

**Ethics/privacy?** Only Customer ID and country are used; profiling for marketing needs consent under GDPR for UK/EU customers; don't use the model for anything that disadvantages individuals.

**Future work:** survival / BG-NBD lifetime-value models, cost-sensitive / prior-shift-aware thresholds, a second year for seasonal validation, A/B test of interventions, margin data.
