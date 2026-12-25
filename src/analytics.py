"""Sales, time, product and customer analytics."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

FREQ = {"Daily": "D", "Weekly": "W", "Monthly": "M", "Quarterly": "Q", "Yearly": "Y"}


def kpis(df: pd.DataFrame) -> dict:
    orders = df["Invoice"].nunique()
    revenue = float(df["Revenue"].sum())
    return {"Total Revenue": revenue,
            "Total Orders": int(orders),
            "Total Products Sold": int(df["Quantity"].sum()),
            "Total Customers": int(df["Customer ID"].nunique()),
            "Unique Products": int(df["StockCode"].nunique()),
            "Average Order Value": revenue / orders if orders else 0.0}


def time_trend(df: pd.DataFrame, freq: str = "Monthly") -> pd.DataFrame:
    period = df["InvoiceDate"].dt.to_period(FREQ[freq])
    out = df.groupby(period).agg(Revenue=("Revenue", "sum"), Units=("Quantity", "sum"),
                                 Orders=("Invoice", "nunique"))
    out["Revenue Growth %"] = out["Revenue"].pct_change() * 100
    out["Sales Growth %"] = out["Units"].pct_change() * 100
    out.index = out.index.astype(str)
    return out.rename_axis("Period").reset_index()


def latest_growth(df: pd.DataFrame) -> dict:
    """Growth of the last COMPLETE month over the month before it."""
    monthly = time_trend(df, "Monthly")
    last = df["InvoiceDate"].max()
    # The shop may be closed on the last days, so allow a 2 day margin
    if last.day < last.days_in_month - 2:
        monthly = monthly.iloc[:-1]
    if len(monthly) < 2:
        return {"month": None, "revenue": None, "sales": None}
    row = monthly.iloc[-1]
    return {"month": row["Period"], "revenue": float(row["Revenue Growth %"]),
            "sales": float(row["Sales Growth %"])}


def seasonality(df: pd.DataFrame):
    d = df["InvoiceDate"]
    by_month = df.groupby(d.dt.month)["Revenue"].sum().rename_axis("Month").reset_index()
    by_day = df.groupby(d.dt.day_name())["Revenue"].sum()
    by_day = by_day.reindex(["Monday", "Tuesday", "Wednesday", "Thursday",
                             "Friday", "Saturday", "Sunday"]).fillna(0)
    by_hour = df.groupby(d.dt.hour)["Revenue"].sum().rename_axis("Hour").reset_index()
    return by_month, by_day.rename_axis("Day").reset_index(), by_hour


def product_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby(["StockCode", "Description", "Category"], observed=True).agg(
        Quantity=("Quantity", "sum"), Revenue=("Revenue", "sum"),
        Orders=("Invoice", "nunique"), Customers=("Customer ID", "nunique"))
    out = out.reset_index().astype({c: str for c in out.index.names})
    return out.sort_values("Revenue", ascending=False)


def category_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.groupby("Category", observed=True).agg(
        Revenue=("Revenue", "sum"), Quantity=("Quantity", "sum"))
    out = out.reset_index().astype({c: str for c in out.index.names})
    return out.sort_values("Revenue", ascending=False)


def new_vs_returning(df: pd.DataFrame) -> pd.DataFrame:
    """Per month: customers buying for the first time (in this data) vs earlier buyers."""
    d = df.dropna(subset=["Customer ID"])
    month = d["InvoiceDate"].dt.to_period("M")
    first = month.groupby(d["Customer ID"]).transform("min")
    kind = np.where(month == first, "New", "Returning")
    out = (pd.DataFrame({"Month": month.astype(str), "Type": kind, "Customer": d["Customer ID"]})
           .groupby(["Month", "Type"])["Customer"].nunique().reset_index(name="Customers"))
    return out


def retention_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Cohort retention %: rows = first purchase month, columns = months since then."""
    d = df.dropna(subset=["Customer ID"])
    month = d["InvoiceDate"].dt.year * 12 + d["InvoiceDate"].dt.month - 1
    first = month.groupby(d["Customer ID"]).transform("min")
    table = (pd.DataFrame({"cohort": first, "offset": month - first, "c": d["Customer ID"]})
             .groupby(["cohort", "offset"])["c"].nunique().unstack())
    table = table.div(table[0], axis=0) * 100
    table.index = [f"{int(m) // 12}-{int(m) % 12 + 1:02d}" for m in table.index]
    return table.round(1)


def segment(r: int, f: int, m: int) -> str:
    if r >= 4 and f >= 4 and m >= 4:
        return "Champions"
    if r >= 3 and f >= 3:
        return "Loyal"
    if r >= 4:
        return "New / Recent"
    if r <= 2 and (f >= 3 or m >= 4):
        return "At Risk"
    if r <= 2:
        return "Hibernating"
    return "Needs Attention"


def customer_table(df: pd.DataFrame, margin: float = 0.30, lifespan_years: float = 3) -> pd.DataFrame:
    """RFM scores, segment and estimated CLV for each customer."""
    d = df.dropna(subset=["Customer ID"])
    if d.empty:
        return pd.DataFrame()
    snapshot = d["InvoiceDate"].max() + pd.Timedelta(days=1)
    c = d.groupby("Customer ID").agg(
        First=("InvoiceDate", "min"), Last=("InvoiceDate", "max"),
        Frequency=("Invoice", "nunique"), Monetary=("Revenue", "sum"))
    c["Recency"] = (snapshot - c["Last"]).dt.days
    c["AvgOrderValue"] = c["Monetary"] / c["Frequency"]

    def score(s, ascending=True):
        pct = s.rank(method="average", ascending=ascending, pct=True)
        return np.ceil(pct * 5).clip(1, 5).astype(int)

    c["R"] = score(c["Recency"], ascending=False)
    c["F"] = score(c["Frequency"])
    c["M"] = score(c["Monetary"])
    c["Segment"] = [segment(r, f, m) for r, f, m in zip(c["R"], c["F"], c["M"])]

    # CLV = AOV x purchases per year x gross margin x expected lifespan (years)
    tenure = (snapshot - c["First"]).dt.days.clip(lower=365)
    c["PurchasesPerYear"] = c["Frequency"] / tenure * 365
    c["CLV_estimate"] = c["AvgOrderValue"] * c["PurchasesPerYear"] * margin * lifespan_years
    return c.drop(columns=["First", "Last"]).reset_index()


def kmeans_segments(customers: pd.DataFrame, seed: int = 42):
    """K-Means on log RFM. k (2 to 6) is chosen by silhouette score."""
    X = StandardScaler().fit_transform(np.log1p(customers[["Recency", "Frequency", "Monetary"]]))
    scores, models = {}, {}
    for k in range(2, min(7, len(customers))):
        models[k] = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        scores[k] = silhouette_score(X, models[k].labels_,
                                     sample_size=min(3000, len(customers)), random_state=seed)
    best = max(scores, key=scores.get)
    out = customers.copy()
    out["Cluster"] = models[best].labels_
    return out, scores, best
