# 📈 AI Stock Price Predictor

A web app that forecasts stock prices of popular Indian companies using a **Deep Learning (LSTM)** model. It is built with **Streamlit**, **TensorFlow/Keras** and **yfinance**.

Pick a company, click one button, and the app downloads historical data, trains an LSTM model, and shows you how the predicted price compares with the actual price.

---

## ✨ Features

- 🏢 Choose from 8 major NSE-listed companies (TCS, Reliance, Infosys, HDFC Bank, ICICI Bank, Tata Motors, SBI, Wipro)
- 📥 Live historical data download using Yahoo Finance (`yfinance`)
- 📊 Key metrics: current, highest and lowest closing price
- 📈 Interactive closing-price chart
- 🤖 Two-layer LSTM model trained on the fly
- 📉 Model accuracy shown as RMSE
- 🆚 Actual vs Predicted price graph
- 📄 Prediction results table
- 📥 Download predictions as a CSV report

---

## 🛠️ Tech Stack

| Purpose | Library |
|---|---|
| Web UI | Streamlit |
| Data collection | yfinance |
| Data handling | Pandas, NumPy |
| Visualization | Matplotlib |
| Preprocessing & metrics | scikit-learn |
| Deep learning | TensorFlow / Keras |

---

## 📁 Project Structure

```
.
├── app.py              # Main Streamlit application
├── requirements.txt    # Python dependencies
└── README.md
```

> Rename `app.py` if your file has a different name, and use that name in the run command below.

---

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/<your-username>/<your-repo-name>.git
cd <your-repo-name>
```

### 2. (Optional) Create a virtual environment

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

Example `requirements.txt`:

```
streamlit
pandas
numpy
matplotlib
yfinance
scikit-learn
tensorflow
```

### 4. Run the app

```bash
streamlit run app.py
```

The app opens in your browser at `http://localhost:8501`.

---

## 🧠 How It Works

1. **Data download** – Daily stock data (from 2018 onwards) is fetched using `yfinance`.
2. **Preprocessing** – Only the `Close` price is used and scaled to the range 0–1 with `MinMaxScaler`.
3. **Train/Test split** – 80% of the data is used for training and 20% for testing.
4. **Sequence creation** – The model looks at the previous **60 days** to predict the next day's price.
5. **Model architecture**

   ```
   LSTM (50 units, return_sequences=True)
   Dropout (0.2)
   LSTM (50 units)
   Dropout (0.2)
   Dense (25)
   Dense (1)
   ```

6. **Training** – Adam optimizer, Mean Squared Error loss, 10 epochs, batch size 32.
7. **Evaluation** – Predictions are converted back to real prices and compared with actual prices using **RMSE**.

---

## 📸 Screenshots

_Add screenshots of your app here._

```
![Home](screenshots/home.png)
![Prediction](screenshots/prediction.png)
```

---

## ⚙️ Customization

- **Add more stocks:** edit the `stock_options` dictionary in `app.py` with any valid Yahoo Finance ticker (NSE tickers end with `.NS`).
- **Change date range:** modify the `start` and `end` values in `yf.download(...)`.
- **Improve accuracy:** increase `epochs`, add more LSTM units, or add more features (Volume, Open, High, Low).

---

## ⚠️ Disclaimer

This project is built for **educational purposes only**. Stock markets are unpredictable, and the predictions made by this model should **not** be treated as financial advice. Do not make investment decisions based on this app.

---

## 🔮 Future Improvements

- Forecast future (unseen) days, not just the test period
- Add technical indicators (RSI, MACD, Moving Averages)
- Compare LSTM with GRU / Prophet / ARIMA
- Save and reuse trained models to avoid retraining
- Deploy on Streamlit Community Cloud

---

## 👨‍💻 Author

**Rohan Birla**
B.Tech CSE (AI/ML)

If you like this project, give it a ⭐ on GitHub!
