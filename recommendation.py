"""Popularity, content-based, item-item collaborative and hybrid recommenders."""
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

METHODS = ["popularity", "content", "collaborative", "hybrid"]


def top_neighbors(X: sparse.csr_matrix, k: int, batch: int = 500) -> sparse.csr_matrix:
    """Cosine similarity between rows of X, keeping only the k nearest (small model)."""
    X = normalize(X).tocsr()
    n = X.shape[0]
    k = min(k, n - 1)
    rows, cols, vals = [], [], []
    for start in range(0, n, batch):
        sim = (X[start:start + batch] @ X.T).toarray()
        for i, line in enumerate(sim):
            line[start + i] = 0  # ignore itself
            if k < 1:
                continue
            idx = np.argpartition(line, -k)[-k:]
            idx = idx[line[idx] > 0]
            rows.extend([start + i] * len(idx))
            cols.extend(idx)
            vals.extend(line[idx])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float32)


def scale(v: np.ndarray) -> np.ndarray:
    top = v.max() if len(v) else 0
    return v / top if top > 0 else v


class Recommender:
    def __init__(self, neighbors: int = 50, weights=(0.6, 0.3, 0.1)):
        self.neighbors = neighbors
        self.weights = weights  # collaborative, content, popularity

    def fit(self, df: pd.DataFrame):
        d = df.dropna(subset=["Customer ID"])
        if d.empty:
            raise ValueError("Recommendations need at least one row with a Customer ID.")
        products = df.drop_duplicates("StockCode")[["StockCode", "Description"]]
        self.items = products["StockCode"].astype(str).to_numpy()
        self.names = dict(zip(self.items, products["Description"].astype(str)))
        self.item_index = {code: i for i, code in enumerate(self.items)}

        pairs = d[["Customer ID", "StockCode"]].drop_duplicates()
        users = pairs["Customer ID"].astype("int64").to_numpy()
        self.users = np.unique(users)
        self.user_index = {u: i for i, u in enumerate(self.users)}
        rows = np.searchsorted(self.users, users)
        cols = pairs["StockCode"].astype(str).map(self.item_index).to_numpy()
        self.matrix = sparse.csr_matrix(
            (np.ones(len(pairs), dtype=np.float32), (rows, cols)),
            shape=(len(self.users), len(self.items)))

        buyers = np.asarray(self.matrix.sum(axis=0)).ravel()
        self.popularity = scale(buyers.astype(float))

        text = [self.names[c] for c in self.items]
        self.tfidf = TfidfVectorizer(stop_words="english", ngram_range=(1, 2),
                                     token_pattern=r"(?u)\b[A-Za-z]{2,}\b")
        self.text_matrix = self.tfidf.fit_transform(text).tocsr()
        self.content_sim = top_neighbors(self.text_matrix, self.neighbors)
        self.collab_sim = top_neighbors(self.matrix.T.tocsr(), self.neighbors)
        return self

    def scores(self, history: np.ndarray, method: str) -> np.ndarray:
        """Score every item for a list of item positions already bought."""
        if method == "popularity" or len(history) == 0:
            return self.popularity.copy()  # cold start fallback
        if method in ("content", "collaborative"):
            sim = self.content_sim if method == "content" else self.collab_sim
            return scale(np.asarray(sim[history].sum(axis=0)).ravel())
        if method == "hybrid":
            w_cf, w_cb, w_pop = self.weights
            return (w_cf * self.scores(history, "collaborative")
                    + w_cb * self.scores(history, "content")
                    + w_pop * self.popularity)
        raise ValueError(f"Unknown method: {method}")

    def history(self, customer_id) -> np.ndarray:
        row = self.user_index.get(customer_id)
        return np.array([], dtype=int) if row is None else self.matrix[row].indices

    def top_n(self, scores: np.ndarray, n: int, exclude) -> np.ndarray:
        scores = scores.astype(float)
        scores[list(exclude)] = -np.inf
        # Popularity breaks ties and fills the list when similarity is zero
        order = np.lexsort((-self.popularity, -scores))
        return order[np.isfinite(scores[order])][:n]

    def table(self, positions, scores) -> pd.DataFrame:
        return pd.DataFrame({"Rank": range(1, len(positions) + 1),
                             "StockCode": self.items[positions],
                             "Description": [self.names[c] for c in self.items[positions]],
                             "Score": np.round(scores[positions], 4)})

    def recommend(self, customer_id=None, method: str = "hybrid", n: int = 10) -> pd.DataFrame:
        history = self.history(customer_id)
        scores = self.scores(history, method)
        return self.table(self.top_n(scores, n, history), scores)

    def similar_products(self, stock_code: str, method: str = "content", n: int = 10) -> pd.DataFrame:
        i = self.item_index.get(str(stock_code))
        if i is None:
            return self.recommend(None, "popularity", n)
        history = np.array([i])
        scores = self.scores(history, method)
        return self.table(self.top_n(scores, n, history), scores)
