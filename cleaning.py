"""Cleaning with cancellations netted against their original purchases."""
import pandas as pd, numpy as np

def load_raw(path):
    xls = pd.read_excel(path, sheet_name=None, engine="openpyxl")
    return pd.concat(xls.values(), ignore_index=True)

def clean(raw):
    df = raw.dropna(subset=["Customer ID"]).copy()
    df["Customer ID"] = df["Customer ID"].astype(int)
    df["Invoice"] = df["Invoice"].astype(str)
    df["IsCancel"] = df["Invoice"].str.startswith("C")
    df = df.sort_values("InvoiceDate").reset_index(drop=True)
    # Net each cancellation against the most recent earlier purchase of the same
    # customer + product + quantity (exact match). Matched pairs are both removed.
    buys = df[(~df.IsCancel) & (df.Quantity > 0)]
    pool = {}
    for idx, k in zip(buys.index, zip(buys["Customer ID"], buys.StockCode, buys.Quantity)):
        pool.setdefault(k, []).append(idx)
    drop, unmatched = set(), 0
    for idx, cid, sc, q, dt in df[df.IsCancel][["Customer ID","StockCode","Quantity","InvoiceDate"]].itertuples():
        lst = pool.get((cid, sc, -q), [])
        cand = [i for i in lst if i not in drop and df.at[i, "InvoiceDate"] <= dt]
        drop.add(idx)
        if cand: drop.add(cand[-1])
        else: unmatched += 1
    df = df.drop(index=list(drop))
    df = df[(df.Quantity > 0) & (df.Price > 0)].copy()
    df["TotalValue"] = df.Quantity * df.Price
    df = df.drop(columns="IsCancel").reset_index(drop=True)
    return df, {"cancellations_unmatched": unmatched, "rows_dropped_for_netting": len(drop)}
