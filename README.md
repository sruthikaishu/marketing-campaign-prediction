# Multi-Brand Marketing Campaign Performance Analysis and Prediction

Predicts campaign **Revenue** (regression) and **Profit/Loss** (classification) for Nykaa, Purplle and Tira marketing campaigns, with a Streamlit app.

## Dataset
- 3 CSV files (Nykaa, Purplle, Tira), 55,555 rows each, 16 columns
- About 5% missing values in every column

## Steps
1. **Data loading** – combined 3 CSVs (166,665 rows) and added a Brand column
2. **Cleaning** – removed rows with missing Revenue, validated ROI using (Revenue − Cost) ÷ Cost (fixed 761 wrong values), removed rows with missing ROI → 157,575 rows
3. **Feature engineering** – Profit_Flag (ROI > 0), multi-label encoding of Channel_Used (6 columns), Month from Date
4. **EDA** – 9 charts: brand, campaign type, channel, top/bottom campaigns, clicks vs revenue, correlation heatmap, outliers, month trend, profit/loss split
5. **Train/test split** – 80/20 (stratified for classification)
6. **Preprocessing** – median/mode imputation and one-hot encoding (fitted on train only), scaling for Logistic Regression
7. **Models** – baseline vs Random Forest, 5-fold cross-validation, hyperparameter tuning
8. **Streamlit app** – enter campaign details and get predictions

## Results
| Model | Metric | Score |
|---|---|---|
| Linear Regression (baseline) | R² | 0.81 |
| **Random Forest Regressor** | **R²** | **0.983** |
| Logistic Regression (baseline) | Accuracy | 95.2% |
| **Random Forest Classifier (tuned)** | **Accuracy** | **98.6%** |

ROI is excluded from the classification model to avoid data leakage.

## Key insights
- Brand, campaign type, channel and month have only small effects on revenue
- Revenue is driven by the funnel: Conversions (0.88), Leads (0.81), Clicks (0.72)
- Higher acquisition cost lowers revenue and ROI
- 76% of campaigns are profitable (mild class imbalance)

## How to run
pip install -r requirements.txt
python -m streamlit run app.py

## Files
- marketing_project.ipynb – full analysis and model building
- app.py – Streamlit app
- revenue_model.pkl, profit_model.pkl – saved models
- reg_columns.pkl, clf_columns.pkl – column lists used by the app
- marketing_feature_engineered.csv – cleaned and feature-engineered data
- - marketing_cleaned.csv – cleaned dataset
