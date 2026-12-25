"""Loading, validation and cleaning of transaction data."""
import pandas as pd

from src.utils import derive_category

REQUIRED = ["Invoice", "StockCode", "Description", "Quantity",
            "InvoiceDate", "Price", "Customer ID", "Country"]

# Column names used by other versions of this data (e.g. the older "Online Retail" file)
ALIASES = {"invoiceno": "Invoice", "invoice": "Invoice", "stockcode": "StockCode",
           "description": "Description", "quantity": "Quantity",
           "invoicedate": "InvoiceDate", "unitprice": "Price", "price": "Price",
           "customerid": "Customer ID", "country": "Country"}

# Stock codes that are charges/adjustments, not products
NON_PRODUCT = {"POST", "DOT", "D", "M", "S", "B", "C2", "PADS", "CRUK",
               "BANK CHARGES", "AMAZONFEE", "ADJUST", "ADJUST2"}


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {c: ALIASES.get(str(c).lower().replace(" ", "").replace("_", ""), c)
              for c in df.columns}
    df = df.rename(columns=rename)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Required: {REQUIRED}")
    return df[REQUIRED]


def read_file(file, name: str) -> pd.DataFrame:
    """Read CSV or Excel (all sheets). `file` can be a path or an uploaded file."""
    if name.lower().endswith(".csv"):
        try:
            df = pd.read_csv(file, dtype={"Invoice": str, "InvoiceNo": str, "StockCode": str})
        except UnicodeDecodeError:
            if hasattr(file, "seek"):
                file.seek(0)
            df = pd.read_csv(file, encoding="latin-1",
                             dtype={"Invoice": str, "InvoiceNo": str, "StockCode": str})
        return standardize_columns(df)
    sheets = pd.read_excel(file, sheet_name=None)
    return pd.concat([standardize_columns(s) for s in sheets.values()], ignore_index=True)


def clean_data(raw: pd.DataFrame):
    """Return (clean_dataframe, cleaning_report_dataframe)."""
    report = []
    df = standardize_columns(raw).copy()

    def log(step):
        report.append({"Step": step, "Rows left": len(df)})

    log("Raw data")
    df["Invoice"] = df["Invoice"].astype(str).str.strip().str.upper()
    df["StockCode"] = df["StockCode"].astype(str).str.strip().str.upper()
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    df["Quantity"] = pd.to_numeric(df["Quantity"], errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Customer ID"] = pd.to_numeric(df["Customer ID"], errors="coerce").astype("Int64")

    df = df.dropna(subset=["InvoiceDate", "Quantity", "Price", "Description"])
    log("Removed missing date/quantity/price/description")
    df = df.drop_duplicates()
    log("Removed exact duplicates")
    df = df[~df["Invoice"].str.startswith("C")]
    log("Removed cancelled invoices")
    df = df[(df["Quantity"] > 0) & (df["Price"] > 0)]
    log("Removed zero/negative quantity or price")
    bad = df["StockCode"].isin(NON_PRODUCT) | df["StockCode"].str.startswith(("TEST", "GIFT_"))
    df = df[~bad]
    log("Removed non-product codes (postage, fees etc.)")

    df["Description"] = df["Description"].astype(str).str.strip().str.upper()
    # One name per product: the most frequent description of each StockCode
    names = (df.groupby(["StockCode", "Description"]).size().reset_index(name="n")
             .sort_values("n", ascending=False).drop_duplicates("StockCode")
             .set_index("StockCode")["Description"])
    df["Description"] = df["StockCode"].map(names)
    df["Country"] = df["Country"].fillna("Unknown").astype(str)
    df["Revenue"] = df["Quantity"] * df["Price"]
    df["Category"] = derive_category(df["Description"])
    if df.empty:
        raise ValueError("No valid rows left after cleaning.")
    return df.sort_values("InvoiceDate").reset_index(drop=True), pd.DataFrame(report)
