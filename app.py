import streamlit as st
import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from prophet import Prophet
from prophet.plot import plot_plotly
import plotly.graph_objs as go
from io import BytesIO

# --- Title ---
st.set_page_config(page_title="Bitcoin Price Forecast", layout="wide")
st.title("📈 Bitcoin Price Prediction using Prophet")

# --- Sidebar ---
st.sidebar.header("Settings")
start_date = st.sidebar.date_input("Start Date", pd.to_datetime("2017-01-01"))
periods = st.sidebar.slider("Days to Forecast", min_value=7, max_value=180, value=30, step=7)

# --- Load Data ---
@st.cache_data
def load_data(start_date):
    df = yf.download('BTC-USD', start=start_date)
    df.reset_index(inplace=True)
    df = df[['Date', 'Close']]
    df.columns = ['ds', 'y']
    return df

st.subheader("📊 Historical Bitcoin Price")
data = load_data(start_date)
st.line_chart(data.set_index('ds')['y'])

# --- Prophet Forecast ---
model = Prophet(daily_seasonality=True)
model.fit(data)

future = model.make_future_dataframe(periods=periods)
forecast = model.predict(future)

# --- Plot forecast ---
st.subheader(f"📉 Forecast for next {periods} days")
fig = plot_plotly(model, forecast)
st.plotly_chart(fig, use_container_width=True)

# --- Data Table ---
st.subheader("🔍 Forecast Data (Last 30 rows)")
st.dataframe(forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].tail(30))

# --- Download CSV ---
def convert_df_to_csv(df):
    return df.to_csv(index=False).enc_
