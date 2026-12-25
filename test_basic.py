import pandas as pd

from src.analytics import kpis
from src.preprocessing import clean_data
from src.recommendation import Recommender


def sample():
    rows = [("1", "10001", "RED MUG", 2, "2011-01-01", 5.0, 1, "UK"),
            ("1", "10002", "BLUE MUG", 1, "2011-01-01", 4.0, 1, "UK"),
            ("2", "10001", "RED MUG", 1, "2011-01-02", 5.0, 2, "UK"),
            ("C3", "10001", "RED MUG", -1, "2011-01-03", 5.0, 2, "UK"),
            ("4", "POST", "POSTAGE", 1, "2011-01-04", 9.0, 2, "UK")]
    return pd.DataFrame(rows, columns=["Invoice", "StockCode", "Description", "Quantity",
                                       "InvoiceDate", "Price", "Customer ID", "Country"])


def test_cleaning_removes_cancelled_and_postage():
    df, _ = clean_data(sample())
    assert len(df) == 3


def test_kpis():
    df, _ = clean_data(sample())
    assert kpis(df)["Total Revenue"] == 19.0
    assert kpis(df)["Total Orders"] == 2


def test_recommendation_skips_bought_items():
    df, _ = clean_data(sample())
    model = Recommender().fit(df)
    assert list(model.recommend(2, "hybrid", 5)["StockCode"]) == ["10002"]
