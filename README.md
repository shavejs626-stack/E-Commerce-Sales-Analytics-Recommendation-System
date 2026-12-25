# E-Commerce Sales Analytics & Recommendation System

Sales analytics, RFM segmentation and product recommendations (popularity, content-based,
item-item collaborative, hybrid) with a Streamlit dashboard.

## Run
    pip install -r requirements.txt
    streamlit run app.py

## Data
UCI Online Retail II (Chen, D., 2012), CC BY 4.0, https://doi.org/10.24432/C5CG6D
The processed file in this repo is a cleaned version of that data.

## Results
See reports/evaluation/model_comparison.csv

## Limitations
Educational project. Categories are derived by keyword rules. CLV is an estimate.
Cold-start, sparse data and popularity bias affect recommendations.
