"""Point-in-time feature builders: every feature uses only data BEFORE the cutoff."""
import pandas as pd, numpy as np
H = 90  # prediction horizon in days

def snapshot_features(df, T):
    """Customer features as of cutoff T (only invoices strictly before T)."""
    h = df[df.InvoiceDate < T]
    inv = (h.groupby(["Customer ID","Invoice"])
             .agg(Date=("InvoiceDate","min"), Val=("TotalValue","sum"),
                  Qty=("Quantity","sum"), Items=("StockCode","nunique"))
             .reset_index().sort_values(["Customer ID","Date"]))
    inv["Gap"] = inv.groupby("Customer ID")["Date"].diff().dt.total_seconds()/86400
    g = inv.groupby("Customer ID")
    f = g.agg(Frequency=("Invoice","nunique"), Monetary=("Val","sum"), Quantity=("Qty","sum"),
              AvgOrderVal=("Val","mean"), AvgItems=("Items","mean"),
              AvgGap=("Gap","mean"), MaxGap=("Gap","max"), StdGap=("Gap","std"),
              First=("Date","min"), Last=("Date","max"))
    f["Recency"] = (T - f.Last).dt.total_seconds()/86400
    f["Age"] = (T - f.First).dt.total_seconds()/86400
    f["Tenure"] = (f.Last - f.First).dt.total_seconds()/86400
    for c in ["AvgGap","MaxGap","StdGap"]: f[c] = f[c].fillna(0)
    # recency relative to the customer's own rhythm (key churn signal)
    f["RecencyToGap"] = f.Recency / (f.AvgGap + 7)
    f["Overdue"] = (f.Recency > f.MaxGap).astype(int)
    for d in (30, 90, 180):
        c = inv[inv.Date >= T - pd.Timedelta(days=d)].groupby("Customer ID").Invoice.nunique()
        f[f"Orders_{d}d"] = c.reindex(f.index).fillna(0)
    prev = inv[(inv.Date < T - pd.Timedelta(days=90)) & (inv.Date >= T - pd.Timedelta(days=180))].groupby("Customer ID").Invoice.nunique()
    f["OrderTrend"] = f["Orders_90d"] - prev.reindex(f.index).fillna(0)
    sp = inv[inv.Date >= T - pd.Timedelta(days=90)].groupby("Customer ID").Val.sum()
    f["Spend_90d"] = sp.reindex(f.index).fillna(0)
    f["SingleOrder"] = (f.Frequency == 1).astype(int)
    f["UniqueProducts"] = h.groupby("Customer ID").StockCode.nunique().reindex(f.index)
    f["IsUK"] = (h.groupby("Customer ID").Country.agg(lambda s: s.iloc[-1]).reindex(f.index) == "United Kingdom").astype(int)
    return f.drop(columns=["First","Last"]).reset_index()

def add_labels(f, df, T, horizon=H):
    fut = df[(df.InvoiceDate >= T) & (df.InvoiceDate < T + pd.Timedelta(days=horizon))]
    spend = fut.groupby("Customer ID").TotalValue.sum()
    f = f.copy()
    f["FutureSpend"] = f["Customer ID"].map(spend).fillna(0.0)
    f["Churn"] = (f.FutureSpend == 0).astype(int)   # 1 = no purchase in next 90 days
    return f

CHURN_FEATURES = ["Recency","Frequency","Monetary","Quantity","AvgOrderVal","AvgItems","AvgGap","MaxGap","StdGap",
    "Age","Tenure","RecencyToGap","Overdue","Orders_30d","Orders_90d","Orders_180d","OrderTrend","Spend_90d",
    "SingleOrder","UniqueProducts","IsUK"]
