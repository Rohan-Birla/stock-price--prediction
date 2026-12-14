import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf
import math

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM, Dropout

# ---------------- PAGE CONFIG ----------------

st.set_page_config(
    page_title="AI Stock Price Predictor",
    page_icon="📈",
    layout="wide"
)

# ---------------- SIDEBAR ----------------

st.sidebar.title("📊 Stock Selection")

stock_options = {
    "Tata Consultancy Services (TCS)": "TCS.NS",
    "Reliance Industries": "RELIANCE.NS",
    "Infosys": "INFY.NS",
    "HDFC Bank": "HDFCBANK.NS",
    "ICICI Bank": "ICICIBANK.NS",
    "Tata Motors": "TATAMOTORS.NS",
    "State Bank of India": "SBIN.NS",
    "Wipro": "WIPRO.NS"
}

selected_company = st.sidebar.selectbox(
    "Choose Company",
    list(stock_options.keys())
)

ticker = stock_options[selected_company]

# ---------------- HEADER ----------------

st.title("📈 AI Stock Price Predictor")
st.subheader("Deep Learning (LSTM) Based Stock Forecasting")

st.success(f"Selected Company : {selected_company}")

# ---------------- BUTTON ----------------

if st.button("🚀 Train & Predict"):

    with st.spinner("Downloading stock data..."):

        df = yf.download(
            ticker,
            start="2018-01-01",
            end="2025-12-31"
        )

    if len(df) == 0:
        st.error("No stock data available.")
        st.stop()

    data = df[['Close']]

    # ---------------- METRICS ----------------

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Current Price",
        f"₹{round(data.iloc[-1].values[0],2)}"
    )

    col2.metric(
        "Highest Price",
        f"₹{round(data.max().values[0],2)}"
    )

    col3.metric(
        "Lowest Price",
        f"₹{round(data.min().values[0],2)}"
    )

    # ---------------- DATASET ----------------

    st.subheader("📋 Dataset Preview")

    st.dataframe(df.head())

    # ---------------- GRAPH ----------------

    st.subheader("📈 Stock Closing Price")

    fig1, ax1 = plt.subplots(figsize=(14,6))

    ax1.plot(data)

    ax1.set_title(f"{selected_company} Stock Price")

    ax1.set_xlabel("Date")
    ax1.set_ylabel("Price")

    st.pyplot(fig1)

    # ---------------- SCALING ----------------

    scaler = MinMaxScaler(feature_range=(0,1))
    scaled_data = scaler.fit_transform(data)

    train_size = int(len(scaled_data) * 0.8)

    train_data = scaled_data[:train_size]

    x_train = []
    y_train = []

    for i in range(60, len(train_data)):
        x_train.append(train_data[i-60:i,0])
        y_train.append(train_data[i,0])

    x_train = np.array(x_train)
    y_train = np.array(y_train)

    x_train = np.reshape(
        x_train,
        (x_train.shape[0],
         x_train.shape[1],
         1)
    )

    # ---------------- MODEL ----------------

    st.subheader("🤖 Training LSTM Model")

    model = Sequential()

    model.add(
        LSTM(
            units=50,
            return_sequences=True,
            input_shape=(60,1)
        )
    )

    model.add(Dropout(0.2))

    model.add(
        LSTM(
            units=50,
            return_sequences=False
        )
    )

    model.add(Dropout(0.2))

    model.add(Dense(25))
    model.add(Dense(1))

    model.compile(
        optimizer='adam',
        loss='mean_squared_error'
    )

    model.fit(
        x_train,
        y_train,
        batch_size=32,
        epochs=10,
        verbose=0
    )

    # ---------------- TEST ----------------

    test_data = scaled_data[train_size-60:]

    x_test = []

    for i in range(60, len(test_data)):
        x_test.append(test_data[i-60:i,0])

    x_test = np.array(x_test)

    x_test = np.reshape(
        x_test,
        (
            x_test.shape[0],
            x_test.shape[1],
            1
        )
    )

    predictions = model.predict(x_test)

    predictions = scaler.inverse_transform(predictions)

    valid = data[train_size:].copy()

    valid["Predictions"] = predictions

    # ---------------- RMSE ----------------

    rmse = math.sqrt(
        mean_squared_error(
            valid["Close"],
            valid["Predictions"]
        )
    )

    st.subheader("📉 Model Accuracy")

    st.metric(
        "RMSE Score",
        round(rmse,2)
    )

    # ---------------- PREDICTION GRAPH ----------------

    st.subheader("📊 Actual vs Predicted Price")

    fig2, ax2 = plt.subplots(figsize=(15,6))

    ax2.plot(
        valid.index,
        valid["Close"],
        label="Actual Price"
    )

    ax2.plot(
        valid.index,
        valid["Predictions"],
        label="Predicted Price"
    )

    ax2.legend()

    ax2.set_title("Stock Price Prediction")

    st.pyplot(fig2)

    # ---------------- TABLE ----------------

    st.subheader("📄 Prediction Results")

    st.dataframe(valid.tail(20))

    # ---------------- DOWNLOAD BUTTON ----------------

    csv = valid.to_csv().encode('utf-8')

    st.download_button(
        "📥 Download Prediction Report",
        csv,
        "stock_prediction.csv",
        "text/csv"
    )

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
"""
### 👨‍💻 Developed By

**Rohan Birla**  
B.Tech CSE (AI/ML)  
AI Stock Price Predictor using LSTM & Streamlit
"""
)