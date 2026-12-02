import streamlit as st
import pandas as pd
import joblib

st.title("📊 Marketing Campaign Performance Predictor")
st.write("Enter campaign details to predict Revenue and Profit/Loss.")

@st.cache_resource
def load_models():
    reg_model = joblib.load("revenue_model.pkl")
    clf_model = joblib.load("profit_model.pkl")
    reg_columns = joblib.load("reg_columns.pkl")
    clf_columns = joblib.load("clf_columns.pkl")
    return reg_model, clf_model, reg_columns, clf_columns

reg_model, clf_model, reg_columns, clf_columns = load_models()

st.subheader("Campaign Details")
col1, col2 = st.columns(2)

with col1:
    brand = st.selectbox("Brand", ["Nykaa", "Purplle", "Tira"])
    campaign_type = st.selectbox("Campaign Type", ["Email", "Influencer", "Paid Ads", "SEO", "Social Media"])
    audience = st.selectbox("Target Audience", ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"])
    segment = st.selectbox("Customer Segment", ["College Students", "Premium Shoppers", "Tier 2 City Customers", "Working Women", "Youth"])
    language = st.selectbox("Language", ["Bengali", "English", "Hindi", "Tamil"])
    channels = st.multiselect("Channels Used", ["Email", "Facebook", "Google", "Instagram", "WhatsApp", "YouTube"], default=["Instagram"])
    month = st.slider("Month", 1, 12, 6)

with col2:
    duration = st.number_input("Duration (days)", 5, 30, 17)
    impressions = st.number_input("Impressions", 10000, 100000, 55000)
    clicks = st.number_input("Clicks", 200, 15000, 4700)
    leads = st.number_input("Leads", 40, 9000, 1900)
    conversions = st.number_input("Conversions", 10, 7000, 1000)
    acq_cost = st.number_input("Acquisition Cost (₹ per customer)", 5.0, 16000.0, 200.0)
    engagement = st.number_input("Engagement Score", 2.0, 31.0, 13.7)
    roi = st.number_input("Expected ROI", -1.0, 80.0, 2.5)


def make_input(extra_name, extra_value, columns):
    row = {
        "Campaign_Type": campaign_type, "Target_Audience": audience,
        "Duration": duration, "Impressions": impressions, "Clicks": clicks,
        "Leads": leads, "Conversions": conversions, "Acquisition_Cost": acq_cost,
        "Language": language, "Engagement_Score": engagement,
        "Customer_Segment": segment, "Brand": brand, "Month": month
    }
    for ch in ["Email", "Facebook", "Google", "Instagram", "WhatsApp", "YouTube"]:
        row[ch] = 1 if ch in channels else 0
    row[extra_name] = extra_value
    data = pd.DataFrame([row])
    data = pd.get_dummies(data, dtype=int)
    return data.reindex(columns=columns, fill_value=0)


price = (roi + 1) * acq_cost
if price < 200 or price > 800:
    st.warning(f"⚠️ These inputs mean a price of ₹{price:,.0f} per order. Real campaigns are ₹200–₹800, so the prediction may not be reliable.")

if st.button("Predict"):
    revenue = reg_model.predict(make_input("ROI", roi, reg_columns))[0]
    profit = clf_model.predict(make_input("Revenue", revenue, clf_columns))[0]

    st.subheader("Results")
    st.metric("Predicted Revenue", f"₹{revenue:,.0f}")
    if profit == 1:
        st.success("✅ This campaign is likely to make a PROFIT")
    else:
        st.error("❌ This campaign is likely to make a LOSS")
    st.subheader("Campaign Funnel")
    funnel = pd.DataFrame({
        "Stage": ["Impressions", "Clicks", "Leads", "Conversions"],
        "Count": [impressions, clicks, leads, conversions]
    })
    st.bar_chart(funnel, x="Stage", y="Count")

    st.subheader("Revenue vs Cost")
    total_cost = acq_cost * conversions
    money = pd.DataFrame({
        "Item": ["Total Cost", "Predicted Revenue"],
        "Amount": [total_cost, revenue]
    })
    st.bar_chart(money, x="Item", y="Amount")