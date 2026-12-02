"""Apriori (level-wise) + association rules, implemented with numpy so it runs anywhere."""
import numpy as np, pandas as pd
from itertools import combinations

NON_PRODUCT = {"POST","DOT","M","D","C2","BANK CHARGES","AMAZONFEE","CRUK","S","B","ADJUST","ADJUST2","TEST001","TEST002","PADS","SP1002"}

def build_basket(df, top_n=60):
    """Boolean invoice x product matrix for the top_n products (by # invoices). ALL invoices are kept
    as the denominator, so support/lift are not inflated by dropping baskets."""
    d = df[~df.StockCode.astype(str).isin(NON_PRODUCT) & df.StockCode.astype(str).str[0].str.isdigit()]
    names = d.groupby("StockCode").Description.agg(lambda s: s.mode().iat[0])
    top = d.groupby("StockCode").Invoice.nunique().nlargest(top_n).index
    sub = d[d.StockCode.isin(top)]
    all_invoices = df.Invoice.unique()
    B = (pd.crosstab(sub.Invoice, sub.StockCode) > 0).reindex(all_invoices, fill_value=False)
    B.columns = [names[c] for c in B.columns]
    return B

def apriori(B, min_support=0.01, max_len=3):
    X = B.values; n = len(X); cols = list(B.columns)
    sup = {(i,): X[:, i].mean() for i in range(len(cols))}
    freq = {k: v for k, v in sup.items() if v >= min_support}
    allf, level = dict(freq), freq
    for size in range(2, max_len + 1):
        items = sorted({i for k in level for i in k})
        cands = set()
        for a in level:
            for b in level:
                u = tuple(sorted(set(a) | set(b)))
                if len(u) == size and all(tuple(sorted(s)) in level for s in combinations(u, size - 1)):
                    cands.add(u)
        level = {}
        for c in cands:
            s = X[:, list(c)].all(axis=1).mean()
            if s >= min_support: level[c] = s
        allf.update(level)
        if not level: break
    return {tuple(cols[i] for i in k): v for k, v in allf.items()}

def rules(freq, min_confidence=0.3, min_lift=1.5):
    """Generate every antecedent -> consequent split of each frequent itemset."""
    fs = {frozenset(k): v for k, v in freq.items()}
    out = []
    for items, s in freq.items():
        if len(items) < 2:
            continue
        for r in range(1, len(items)):
            for ante in combinations(items, r):
                cons = tuple(i for i in items if i not in ante)
                sa, sc = fs[frozenset(ante)], fs[frozenset(cons)]
                conf, lift = s / sa, s / (sa * sc)
                if conf >= min_confidence and lift >= min_lift:
                    out.append({"antecedents": " + ".join(ante), "consequents": " + ".join(cons),
                                "support": s, "confidence": conf, "lift": lift, "leverage": s - sa * sc})
    return pd.DataFrame(out).sort_values("lift", ascending=False).reset_index(drop=True)
