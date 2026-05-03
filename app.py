import yfinance as yf
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
import numpy as np
import datetime as dt

st.set_page_config(page_title="Stock Predictor", layout="wide")

st.title("📈 Stock Price Predictor")
st.write("AI-based stock prediction using Linear Regression")

# Sidebar
with st.sidebar:
    st.header("⚙️ Settings")
    stock = st.text_input("Stock Symbol", "AAPL")
    start_date = st.date_input("Start Date", dt.date(2020, 1, 1))
    end_date = st.date_input("End Date", dt.date(2024, 1, 1))
    run = st.button("🚀 Predict")

if run:
    with st.spinner("Fetching data... ⏳"):
        data = yf.download(stock, start=start_date, end=end_date)

    if data.empty:
        st.error("Invalid stock symbol or no data found")
        st.stop()

    data = data[['Close']]
    data['Prediction'] = data['Close'].shift(-30)

    X = np.array(data.drop(['Prediction'], axis=1))[:-30]
    y = np.array(data['Prediction'])[:-30]

    model = LinearRegression()
    model.fit(X, y)

    future = data.drop(['Prediction'], axis=1)[-30:]
    future = np.array(future)

    predictions = model.predict(future)

    last_date = data.index[-1]
    future_dates = [last_date + dt.timedelta(days=i) for i in range(1, 31)]

    pred_df = pd.DataFrame({
        "Date": future_dates,
        "Predicted Price": predictions
    })

    # Metrics
    st.subheader(f"📊 Analysis for {stock.upper()}")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("📅 Data Points", len(data))

    with col2:
        st.metric("💰 Latest Price", round(data['Close'].iloc[-1], 2))

    # Charts
    st.subheader("📈 Historical Prices")
    st.line_chart(data['Close'])

    st.subheader("🔮 Future Predictions")
    st.line_chart(pred_df.set_index("Date"))

    st.write(pred_df)