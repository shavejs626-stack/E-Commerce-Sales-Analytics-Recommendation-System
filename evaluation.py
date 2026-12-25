"""Time-based split and ranking metrics."""
import numpy as np
import pandas as pd

from src.recommendation import METHODS


def time_split(df: pd.DataFrame, test_days: int, valid_days: int):
    """train < valid < test by date, so the future never leaks into training."""
    end = df["InvoiceDate"].max()
    test_start = end - pd.Timedelta(days=test_days)
    valid_start = test_start - pd.Timedelta(days=valid_days)
    train = df[df["InvoiceDate"] < valid_start]
    valid = df[(df["InvoiceDate"] >= valid_start) & (df["InvoiceDate"] < test_start)]
    test = df[df["InvoiceDate"] >= test_start]
    if train.empty or valid.empty or test.empty:
        raise ValueError("Date range too short for this split. Reduce test_days/valid_days.")
    return train, valid, test


def ground_truth(model, future: pd.DataFrame) -> dict:
    """Items each known customer bought later and had NOT bought in training."""
    d = future.dropna(subset=["Customer ID"])
    truth = {}
    for user, codes in d.groupby("Customer ID")["StockCode"]:
        if user not in model.user_index:
            continue  # cold-start customer
        items = {model.item_index[c] for c in codes.astype(str) if c in model.item_index}
        items -= set(model.history(user))
        if items:
            truth[user] = items
    return truth


def evaluate(model, future: pd.DataFrame, k: int = 10, max_users: int = 2000,
             methods=METHODS, seed: int = 42) -> pd.DataFrame:
    truth = ground_truth(model, future)
    users = sorted(truth)
    if not users:
        raise ValueError("No customer has new purchases in the evaluation period.")
    if len(users) > max_users:
        users = list(np.random.default_rng(seed).choice(users, max_users, replace=False))

    text = model.text_matrix  # TF-IDF rows are already L2 normalised
    pop_rank = pd.Series(model.popularity).rank(pct=True).to_numpy()
    rows = []
    for method in methods:
        precision, recall, ap, ndcg, diversity, popularity = [], [], [], [], [], []
        shown = set()
        for user in users:
            history = model.history(user)
            recs = model.top_n(model.scores(history, method), k, history)
            relevant = truth[user]
            hits = np.array([item in relevant for item in recs], dtype=float)
            ideal = min(len(relevant), k)
            discount = 1 / np.log2(np.arange(2, len(hits) + 2))
            precision.append(hits.sum() / k)
            recall.append(hits.sum() / len(relevant))
            ap.append((np.cumsum(hits) / np.arange(1, len(hits) + 1) * hits).sum() / ideal)
            ndcg.append((hits * discount).sum() / (1 / np.log2(np.arange(2, ideal + 2))).sum())
            shown.update(recs)
            popularity.append(pop_rank[recs].mean())
            if len(recs) > 1:
                sim = (text[recs] @ text[recs].T).toarray()
                pairs = sim[np.triu_indices(len(recs), 1)]
                diversity.append(1 - pairs.mean())
        rows.append({"Model": method,
                     f"Precision@{k}": np.mean(precision), f"Recall@{k}": np.mean(recall),
                     f"MAP@{k}": np.mean(ap), f"NDCG@{k}": np.mean(ndcg),
                     "Coverage": len(shown) / len(model.items),
                     "Diversity": np.mean(diversity) if diversity else 0.0,
                     "AvgPopularityPercentile": np.mean(popularity),
                     "Users": len(users)})
    return pd.DataFrame(rows)


def tune_weights(model, valid: pd.DataFrame, k: int = 10, max_users: int = 500):
    """Pick hybrid weights (collab, content, popularity) on VALIDATION data only."""
    grid = [(0.8, 0.1, 0.1), (0.6, 0.3, 0.1), (0.6, 0.1, 0.3),
            (0.4, 0.4, 0.2), (0.4, 0.2, 0.4), (1.0, 0.0, 0.0)]
    results = []
    for w in grid:
        model.weights = w
        row = evaluate(model, valid, k, max_users, methods=["hybrid"]).iloc[0]
        results.append({"weights": w, f"NDCG@{k}": row[f"NDCG@{k}"]})
    table = pd.DataFrame(results)
    model.weights = table.loc[table[f"NDCG@{k}"].idxmax(), "weights"]
    return model.weights, table
