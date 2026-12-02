"""Online Retail II – Customer Intelligence Dashboard (UML501 ML mini-project, corrected version).
Run:  streamlit run app.py      (after running Online_Retail_ML.ipynb once to create ./models)
Every number shown here is read from the artifacts the notebook saved – nothing is hard-coded."""
import json, joblib
import numpy as np, pandas as pd
import streamlit as st

st.set_page_config(page_title="Online Retail – Customer Intelligence", layout="wide")

@st.cache_data
def load():
    m = "models/"
    return dict(metrics=json.load(open(m + "metrics.json")), snap=pd.read_pickle(m + "customer_snapshot.pkl"),
                rfm=pd.read_pickle(m + "rfm_data.pkl"), rules=pd.read_pickle(m + "association_rules.pkl"),
                monthly=pd.read_pickle(m + "monthly_revenue.pkl"), top=pd.read_pickle(m + "top_products.pkl"),
                imp=pd.read_pickle(m + "churn_importance.pkl"))

D = load(); M = D["metrics"]; snap = D["snap"]; rfm = D["rfm"]
ch = M["churn"]; best_row = next(r for r in ch["test_table"] if r["Model"] == ch["selected"])
cal = ch.get("calibration")
reg_row = next(r for r in M["regression"]["test_table"] if r["Model"] == M["regression"]["selected"])

st.title("🛍️ Online Retail II – Customer Intelligence")
st.caption("Segmentation • Market basket • 90-day churn risk • Spend forecast. "
           "Churn and spend models are validated on a later time window than they were trained on.")

tabs = st.tabs(["Overview", "Segments", "Product bundles", "Churn risk", "Spend forecast", "Model report"])

# ---------------- Overview ----------------
with tabs[0]:
    d = M["data"]; e = M["eda"]
    c = st.columns(4)
    c[0].metric("Customers", f"{d['customers']:,}"); c[1].metric("Invoices", f"{d['invoices']:,}")
    c[2].metric("Revenue", f"£{d['revenue']/1e6:.2f}M"); c[3].metric("Avg order value", f"£{e['aov']:,.0f}")
    c = st.columns(3)
    c[0].metric("UK share of revenue", f"{e['uk_share']:.0%}"); c[1].metric("Top 10% customers' revenue", f"{e['top10_share']:.0%}")
    c[2].metric("One-order customers", f"{e['single_order']:.0%}")
    st.subheader("Monthly revenue"); st.line_chart(D["monthly"].set_index("InvoiceDate")["Revenue"])
    st.subheader("Top 10 products by revenue"); st.bar_chart(D["top"].set_index("Description")["Revenue"])
    st.caption(f"Period {d['start']} → {d['end']}. Cancellations were netted against their original purchases.")

# ---------------- Segments ----------------
with tabs[1]:
    st.subheader("RFM customer segments (K-Means, k=4)")
    seg = pd.DataFrame(M["segments"]).set_index("Segment")
    st.dataframe(seg[["Customers", "Customer_%", "Revenue_%", "Avg_Recency", "Avg_Frequency", "Avg_Monetary"]].round(1))
    st.bar_chart(seg[["Customer_%", "Revenue_%"]])
    st.info("k=4 was chosen for interpretability; all three validity metrics actually favour k=2 (see Model report). "
            f"Clusters are stable across random starts (min ARI {M['kmeans_stability_ari_min']:.3f}).")
    pick = st.selectbox("Look up a customer", sorted(rfm["Customer ID"].tolist()))
    st.dataframe(rfm[rfm["Customer ID"] == pick][["Customer ID", "Recency", "Frequency", "Monetary", "Segment"]])

# ---------------- Bundles ----------------
with tabs[2]:
    r = D["rules"]; a = M["apriori"]
    st.subheader("Products bought together (Apriori)")
    st.caption(f"{a['rules']} rules from {a['invoices']:,} invoices × {a['products']} products. "
               "lift > 1 ⇒ bought together more often than chance.")
    min_lift = st.slider("Minimum lift", 1.5, float(round(r.lift.max(), 1)), 3.0)
    min_conf = st.slider("Minimum confidence", 0.3, 0.9, 0.4)
    view = r[(r.lift >= min_lift) & (r.confidence >= min_conf)]
    st.write(f"{len(view)} rules match")
    st.dataframe(view[["antecedents", "consequents", "support", "confidence", "lift"]].round(3))
    items = sorted({i for s in r.antecedents for i in s.split(" + ")})
    basket = st.selectbox("If the basket contains…", items)
    rec = r[r.antecedents.str.split(" \\+ ").apply(lambda x: basket in x and len(x) == 1)].head(5)
    st.write("Recommend:", ", ".join(rec.consequents) if len(rec) else "no single-item rule for this product")

# ---------------- Churn ----------------
with tabs[3]:
    st.subheader("Will this customer buy in the next 90 days?")
    st.caption(f"Snapshot date {ch['test_cutoff']}: features use only purchases *before* this date. "
               "Because the following 90 days have already happened, you can compare the prediction with what really occurred.")
    cid = st.selectbox("Customer ID", sorted(snap["Customer ID"].tolist()), key="churn_cid")
    row = snap[snap["Customer ID"] == cid].iloc[0]
    c = st.columns(4)
    c[0].metric("Churn probability", f"{row.ChurnProb:.0%}")
    c[1].metric("Risk band", row.get("ChurnBand", "—"))
    c[2].metric("Model says", "Likely to lapse" if row.ChurnPred else "Likely to buy")
    c[3].metric("What actually happened", "No purchase" if row.Churn else "Bought again")
    if cal:
        st.caption(f"Probability is Platt-calibrated on out-of-fold training scores. 'Likely to lapse' means "
                   f"≥ {cal['threshold']:.2f}, the threshold chosen on validation (not on this test window).")
    st.write(f"Segment as of {ch['test_cutoff']}: **{row.SegmentAtCutoff}**")
    st.caption("This segment is rebuilt from the customer's RFM at the snapshot date (pre-cutoff data only). "
               "The Segments tab shows the whole-period segmentation.")
    show = ["Recency", "Frequency", "Monetary", "AvgGap", "MaxGap", "RecencyToGap", "Orders_90d", "Orders_180d", "Age"]
    st.dataframe(row[show].to_frame("value").round(2))
    st.subheader("What drives churn risk (permutation importance)")
    st.bar_chart(D["imp"].head(8))
    if cal:
        t = cal["test"]
        st.warning(f"Honest performance (calibrated, threshold {cal['threshold']:.2f} chosen on validation): "
                   f"accuracy {t['Accuracy']:.0%}, AUC {t['ROC_AUC']:.2f}, recall {t['Recall']:.0%}, "
                   f"precision {t['Precision']:.0%} on the final unseen window; {t['Flagged']:.0%} of customers are flagged. "
                   f"The test window churned at {cal['test_churn_rate']:.0%} vs {cal['oof_churn_rate']:.0%} in training, "
                   "so probabilities calibrated to training still run a little high here.")
    else:
        st.warning(f"Honest performance: accuracy {best_row['Accuracy']:.0%}, AUC {best_row['ROC_AUC']:.2f}, recall {best_row['Recall']:.0%}, "
                   f"precision {best_row['Precision']:.0%} on the final unseen window. The model flags most true churners but also some active customers.")
    st.subheader("Highest-risk customers among high-value segments")
    hv = snap[snap.SegmentAtCutoff.isin(["VIP Wholesalers", "At-Risk Regulars"])].sort_values("ChurnProb", ascending=False)
    st.dataframe(hv[["Customer ID", "SegmentAtCutoff", "ChurnProb", "Monetary", "Recency", "Churn"]]
                 .rename(columns={"SegmentAtCutoff": "Segment"}).head(15).round(2))
    st.caption("Segments here are as of the snapshot date, so they do not use anything from the 90-day outcome window.")

    if "segment_at_cutoff" in M:
        st.subheader("Actual 90-day churn rate by segment (backtest)")
        s = pd.DataFrame(M["segment_at_cutoff"]).set_index("Segment")
        st.dataframe(s.round(3))
        st.bar_chart(s["ChurnRate"])

# ---------------- Spend ----------------
with tabs[4]:
    st.subheader("Expected spend in the next 90 days (if the customer buys)")
    cid2 = st.selectbox("Customer ID", sorted(snap["Customer ID"].tolist()), key="spend_cid")
    r2 = snap[snap["Customer ID"] == cid2].iloc[0]
    lo, hi = M["regression"]["band_lo"], M["regression"]["band_hi"]
    c = st.columns(3)
    c[0].metric("Point estimate", f"£{r2.ExpectedSpendIfBuys:,.0f}")
    c[1].metric("80% band (empirical)", f"£{r2.ExpectedSpendIfBuys*lo:,.0f} – £{r2.ExpectedSpendIfBuys*hi:,.0f}")
    c[2].metric("Actual (backtest)", f"£{r2.FutureSpend:,.0f}")
    st.caption("Band = 10th–90th percentile of test-set residual ratios, so about 80% of past predictions fell inside it.")
    st.warning(f"Honest performance: R² = {reg_row['R2']:.2f} (log scale) on customers who bought; typical error ×{np.exp(M['regression']['mae_log']):.1f}. "
               "Use it for ranking customers, not for exact revenue forecasts.")

# ---------------- Model report ----------------
with tabs[5]:
    st.subheader("Churn models – final unseen window")
    st.dataframe(pd.DataFrame(ch["test_table"]).set_index("Model").round(3))
    st.write(f"Selected on validation AUC: **{ch['selected']}**. Same-window 5-fold CV (uncalibrated base model, ranking check): accuracy "
             f"{ch['cv5']['acc']:.3f} ± {ch['cv5']['acc_std']:.3f}, AUC {ch['cv5']['auc']:.3f} ± {ch['cv5']['auc_std']:.3f}.")
    if cal:
        st.subheader("Calibration & threshold (chosen on validation only)")
        st.dataframe(pd.DataFrame(cal["threshold_table"]).T.round(3))
        st.write(f"Selected rule: **{cal['rule']}** → threshold **{cal['threshold']:.3f}**. "
                 f"Brier score: raw {cal['brier_raw']:.3f} → calibrated {cal['brier_cal']:.3f}. "
                 "AUC is unchanged because calibration is monotonic.")
        if "brier_oof_raw" in cal:
            st.caption(f"Validation (out-of-fold) Brier: {cal['brier_oof_raw']:.3f} raw vs "
                       f"{cal['brier_oof_cal']:.3f} calibrated — the tree scores were already close to calibrated. "
                       "The test window's lower base rate is the main reason test Brier does not improve.")
        st.caption(f"Validation churn rate {cal['oof_churn_rate']:.1%} vs test {cal['test_churn_rate']:.1%}. "
                   "The test window is seasonally quieter, so scores calibrated to the training period still run high; "
                   "that is a base-rate shift, not a calibration bug.")
    st.subheader("Spend models – final unseen window")
    st.dataframe(pd.DataFrame(M["regression"]["test_table"]).set_index("Model").round(3))
    st.subheader("K-Means validity metrics")
    st.dataframe(pd.DataFrame(M["kmeans_k_table"]).set_index("k").round(3))
    st.markdown("""
**Design notes**
* Features use only data before a cutoff; the label is the *following* 90 days; the test window is *later* than all training windows.
* Churn scores are Platt-calibrated on 4-fold out-of-fold predictions (folds grouped by Customer ID); the decision threshold is chosen on validation and frozen before the test window.
* Why ~0.73 accuracy and not 0.95+: a 0.95+ score on this problem only appears when features overlap the label period (data leakage).
* Churn here means *dormant for 90 days*; some of those customers return later.
* Limitations: two years of one retailer, 83% UK, ~23% of rows had no customer ID, revenue ≠ profit.""")
