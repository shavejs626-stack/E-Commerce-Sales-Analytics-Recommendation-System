"""Streamlit dashboard. Run: streamlit run app.py"""
import io

import joblib
import pandas as pd
import plotly.express as px
import streamlit as st

import src.analytics as an
from src.preprocessing import clean_data, read_file
from src.recommendation import METHODS, Recommender
from src.utils import ROOT, load_config, to_csv_bytes, to_excel_bytes, to_pdf_bytes

st.set_page_config(page_title="E-Commerce Analytics", page_icon="🛒", layout="wide")
CFG = load_config()
GBP_TO_INR = 118.68  # 1 GBP in INR


def inr(value, decimals=0):
    """Rupee format with Indian commas, e.g. 1234567 -> ₹12,34,567"""
    whole, _, frac = f"{abs(value):.{decimals}f}".partition(".")
    head, tail = whole[:-3], whole[-3:]
    groups = []
    while head:
        groups.insert(0, head[-2:])
        head = head[:-2]
    text = ",".join(groups + [tail]) + (f".{frac}" if frac else "")
    return ("-₹" if value < 0 else "₹") + text


DATA_PATH = ROOT / "data" / "processed" / "clean.parquet"
MODEL_PATH = ROOT / "models" / "recommender.joblib"
EVAL_PATH = ROOT / "reports" / "evaluation" / "model_comparison.csv"


def build_model(df):
    return Recommender(CFG["neighbors"], tuple(CFG["hybrid_weights"])).fit(df)


@st.cache_resource(show_spinner="Loading data...", max_entries=2)
def load_saved():
    df = pd.read_parquet(DATA_PATH)
    df = df.astype({
        c: "category" for c in
        ["Invoice", "StockCode", "Description", "Country", "Category"]
    })
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else build_model(df)
    return df, model, None


@st.cache_resource(show_spinner="Cleaning file and training models...", max_entries=2)
def load_upload(content: bytes, name: str):
    df, report = clean_data(read_file(io.BytesIO(content), name))
    has_customers = df["Customer ID"].notna().any()
    return df, build_model(df) if has_customers else None, report


# ---------- Data source ----------
st.sidebar.title("🛒 Controls")
upload = st.sidebar.file_uploader(
    "Upload CSV / Excel (optional)",
    type=["csv", "xlsx"]
)

try:
    if upload is not None:
        data, model, clean_report = load_upload(
            upload.getvalue(), upload.name
        )
    elif DATA_PATH.exists():
        data, model, clean_report = load_saved()
    else:
        st.info(
            "No processed data found. Upload a CSV or Excel file from the sidebar."
        )
        st.stop()

except Exception as error:
    st.error(f"Could not load data: {error}")
    st.stop()


if clean_report is None:
    path = ROOT / "reports" / "cleaning_report.csv"
    clean_report = pd.read_csv(path) if path.exists() else None


# ---------- Currency ----------
rate = st.sidebar.number_input(
    "Exchange rate (₹ per unit of data currency)",
    min_value=0.01,
    value=GBP_TO_INR,
    help="Dataset is in GBP. Use 1 if your upload is already in ₹."
)

data = data.assign(
    Price=data["Price"] * rate,
    Revenue=data["Revenue"] * rate
)


# ---------- Filters ----------
low = data["InvoiceDate"].min().date()
high = data["InvoiceDate"].max().date()

dates = st.sidebar.date_input(
    "Date range",
    (low, high),
    min_value=low,
    max_value=high
)

start, end = (dates[0], dates[-1]) if len(dates) else (low, high)

categories = st.sidebar.multiselect(
    "Category (derived)",
    sorted(data["Category"].astype(str).unique())
)

# ---------- COUNTRY FILTER: INDIA ONLY ----------
# This changes the displayed country label, not the actual transaction origin.
data["Country"] = "India"

countries = st.sidebar.multiselect(
    "Country",
    ["India"],
    default=["India"]
)

products = st.sidebar.multiselect(
    "Product",
    sorted(data["Description"].astype(str).unique())
)

customers = st.sidebar.multiselect(
    "Customer ID",
    sorted(int(c) for c in data["Customer ID"].dropna().unique())
)


mask = (
    (data["InvoiceDate"] >= pd.Timestamp(start))
    & (data["InvoiceDate"] < pd.Timestamp(end) + pd.Timedelta(days=1))
)

for column, chosen in [
    ("Category", categories),
    ("Country", countries),
    ("Description", products),
    ("Customer ID", customers)
]:
    if chosen:
        mask &= data[column].isin(chosen).fillna(False).astype(bool)

df = data[mask]


# ---------- Dashboard Title ----------
st.title("E-Commerce Sales Analytics & Recommendation System")

st.caption(
    "Educational project. Categories are derived from descriptions. "
    "CLV is an estimate. Amounts in ₹."
)

if df.empty:
    st.warning("No rows match these filters. Change the filters.")
    st.stop()


# ---------- KPIs ----------
k = an.kpis(df)
growth = an.latest_growth(df)

cols = st.columns(3)

cols[0].metric("Total Revenue", inr(k["Total Revenue"]))
cols[1].metric("Total Orders", f"{k['Total Orders']:,}")
cols[2].metric(
    "Products Sold (units)",
    f"{k['Total Products Sold']:,}"
)

cols = st.columns(3)

cols[0].metric("Customers", f"{k['Total Customers']:,}")
cols[1].metric(
    "Average Order Value",
    inr(k["Average Order Value"], 2)
)
cols[2].metric("Unique Products", f"{k['Unique Products']:,}")


def pct(value):
    return (
        "N/A"
        if value is None or pd.isna(value)
        else f"{value:+.1f}%"
    )


cols = st.columns(2)

cols[0].metric(
    f"Revenue Growth ({growth['month'] or 'N/A'})",
    pct(growth["revenue"])
)

cols[1].metric(
    f"Sales Growth ({growth['month'] or 'N/A'})",
    pct(growth["sales"])
)


# ---------- Tabs ----------
tabs = st.tabs([
    "📈 Sales",
    "📦 Products",
    "👥 Customers",
    "🎯 Recommendations",
    "🧹 Data & Reports"
])

product_df = an.product_table(df)
category_df = an.category_table(df)
monthly_df = an.time_trend(df, "Monthly")

customer_df = an.customer_table(
    df,
    CFG["gross_margin"],
    CFG["lifespan_years"]
)


# ---------- Sales ----------
with tabs[0]:

    freq = st.radio(
        "Trend by",
        list(an.FREQ),
        index=2,
        horizontal=True
    )

    trend = an.time_trend(df, freq)

    st.plotly_chart(
        px.line(
            trend,
            x="Period",
            y="Revenue",
            title=f"{freq} revenue"
        )
    )

    st.plotly_chart(
        px.bar(
            monthly_df,
            x="Period",
            y="Units",
            title="Monthly units sold"
        )
    )

    by_month, by_day, by_hour = an.seasonality(df)

    a, b = st.columns(2)

    a.plotly_chart(
        px.bar(
            by_month,
            x="Month",
            y="Revenue",
            title="Seasonality: month of year"
        )
    )

    b.plotly_chart(
        px.bar(
            by_day,
            x="Day",
            y="Revenue",
            title="Revenue by weekday"
        )
    )

    st.plotly_chart(
        px.bar(
            by_hour,
            x="Hour",
            y="Revenue",
            title="Peak hours"
        )
    )

    peak = trend.loc[trend["Revenue"].idxmax()]
    top_cat = category_df.iloc[0]

    st.subheader("Insights")

    st.markdown(
        f"- Peak {freq.lower()} period: **{peak['Period']}** "
        f"({inr(peak['Revenue'])}). "
        "Is se pehle stock aur marketing plan karein.\n"
        f"- Top derived category: **{top_cat['Category']}** "
        f"({top_cat['Revenue'] / k['Total Revenue']:.0%} revenue).\n"
        f"- Top 10 products ka revenue share: "
        f"**{product_df.head(10)['Revenue'].sum() / k['Total Revenue']:.0%}**."
    )

    st.dataframe(trend, hide_index=True)


# ---------- Products ----------
with tabs[1]:

    metric = st.radio(
        "Rank by",
        ["Revenue", "Quantity"],
        horizontal=True
    )

    top = product_df.nlargest(10, metric)

    st.plotly_chart(
        px.bar(
            top,
            x=metric,
            y="Description",
            orientation="h",
            title="Best-selling products"
        ).update_yaxes(autorange="reversed")
    )

    st.subheader("Least-selling products")

    st.dataframe(
        product_df.nsmallest(10, metric),
        hide_index=True
    )

    st.plotly_chart(
        px.pie(
            category_df,
            names="Category",
            values="Revenue",
            title="Revenue by category (derived)"
        )
    )

    st.plotly_chart(
        px.bar(
            category_df,
            x="Category",
            y="Quantity",
            title="Category comparison"
        )
    )

    name = st.selectbox(
        "Product demand trend",
        product_df["Description"].head(500)
    )

    demand = an.time_trend(
        df[df["Description"] == name],
        "Monthly"
    )

    st.plotly_chart(
        px.line(
            demand,
            x="Period",
            y="Units",
            markers=True,
            title=str(name)
        )
    )

    st.dataframe(product_df, hide_index=True)


# ---------- Customers ----------
with tabs[2]:

    if customer_df.empty:

        st.info("No Customer ID in the selected data.")

    else:

        repeat = (customer_df["Frequency"] > 1).mean()

        a, b, c = st.columns(3)

        a.metric("Repeat customer rate", f"{repeat:.1%}")

        b.metric(
            "Avg orders per customer",
            f"{customer_df['Frequency'].mean():.2f}"
        )

        c.metric(
            "Avg spend per customer",
            inr(customer_df["Monetary"].mean())
        )

        st.caption(
            "New/Returning is relative to the filtered data."
        )

        st.plotly_chart(
            px.bar(
                an.new_vs_returning(df),
                x="Month",
                y="Customers",
                color="Type"
            )
        )

        seg = (
            customer_df["Segment"]
            .value_counts()
            .rename_axis("Segment")
            .reset_index(name="Customers")
        )

        st.plotly_chart(
            px.bar(
                seg,
                x="Segment",
                y="Customers",
                title="RFM segments"
            )
        )

        st.plotly_chart(
            px.scatter(
                customer_df,
                x="Recency",
                y="Monetary",
                color="Segment",
                size="Frequency",
                log_y=True,
                title="RFM map"
            )
        )

        corr = customer_df[
            [
                "Recency",
                "Frequency",
                "Monetary",
                "AvgOrderValue",
                "CLV_estimate"
            ]
        ].corr()

        st.plotly_chart(
            px.imshow(
                corr,
                text_auto=".2f",
                title="Correlation heatmap"
            )
        )

        st.plotly_chart(
            px.imshow(
                an.retention_matrix(df),
                aspect="auto",
                title="Cohort retention %",
                labels={"x": "Months since first order"}
            )
        )

        st.caption(
            f"CLV = AOV × purchases/year × "
            f"{CFG['gross_margin']:.0%} margin × "
            f"{CFG['lifespan_years']} years (assumption)"
        )

        st.subheader("High-value customers")

        st.dataframe(
            customer_df.nlargest(20, "CLV_estimate"),
            hide_index=True
        )


# ---------- Recommendations ----------
rec_df = pd.DataFrame()

with tabs[3]:

    if model is None:

        st.info("Recommendations need Customer ID values.")

    else:

        st.caption(
            "Models use the full dataset; sidebar filters do not apply here."
        )

        mode = st.radio(
            "Recommend for",
            ["Customer", "Product", "New visitor"],
            horizontal=True
        )

        n = st.slider("How many", 5, 20, 10)

        if mode == "Customer":

            user = st.selectbox(
                "Customer",
                [int(u) for u in model.users]
            )

            method = st.selectbox(
                "Algorithm",
                METHODS,
                index=3
            )

            rec_df = model.recommend(user, method, n)

            bought = [
                model.names[c]
                for c in model.items[model.history(user)]
            ]

            with st.expander(f"Already bought ({len(bought)})"):
                st.write(bought)

        elif mode == "Product":

            codes = {
                f"{model.names[c]} ({c})": c
                for c in model.items
            }

            choice = st.selectbox(
                "Product",
                sorted(codes)
            )

            method = st.selectbox(
                "Algorithm",
                ["content", "collaborative", "hybrid"]
            )

            rec_df = model.similar_products(
                codes[choice],
                method,
                n
            )

        else:

            st.write("Cold start: popularity fallback.")

            rec_df = model.recommend(
                None,
                "popularity",
                n
            )

        st.dataframe(rec_df, hide_index=True)

        if upload is None and EVAL_PATH.exists():

            st.subheader("Model comparison (test period)")

            comparison = pd.read_csv(EVAL_PATH)

            st.dataframe(comparison, hide_index=True)

            metric_cols = [
                c for c in comparison.columns if "@" in c
            ]

            st.plotly_chart(
                px.bar(
                    comparison,
                    x="Model",
                    y=metric_cols,
                    barmode="group"
                )
            )


# ---------- Data & Reports ----------
with tabs[4]:

    if clean_report is not None:

        st.subheader("Data cleaning report")

        st.dataframe(clean_report, hide_index=True)

    st.subheader("Filtered transactions (first 1,000)")

    st.dataframe(df.head(1000), hide_index=True)

    reports = {
        "Sales": an.time_trend(df, "Daily"),
        "Monthly Revenue": monthly_df,
        "Products": product_df,
        "Customers": customer_df,
        "Recommendations": rec_df
    }

    choice = st.selectbox(
        "Report",
        list(reports)
    )

    report = reports[choice]

    if report.empty:

        st.info("This report is empty.")

    else:

        file_name = choice.lower().replace(" ", "_")

        st.download_button(
            "Download CSV",
            to_csv_bytes(report),
            f"{file_name}.csv",
            "text/csv"
        )

        if st.button("Prepare Excel and PDF"):

            st.download_button(
                "Download Excel",
                to_excel_bytes({choice: report}),
                f"{file_name}.xlsx"
            )

            st.download_button(
                "Download PDF (top 25 rows)",
                to_pdf_bytes(
                    f"{choice} Report ({start} to {end}), amounts in INR",
                    {choice: report}
                ),
                f"{file_name}.pdf",
                "application/pdf"
            )
