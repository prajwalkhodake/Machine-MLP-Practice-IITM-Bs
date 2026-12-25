import pandas as pd
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/airline-passengers.csv"
data = pd.read_csv(url, index_col='Month', parse_dates=True)
series = data['Passengers']

train = series.iloc[:-10]
test = series.iloc[-10:]

p_val_train = adfuller(train)[1]
print(f"Q3 p-value: {p_val_train:.2f}")

train_diff = train.diff().dropna()
print(f"Q4 mean: {train_diff.mean():.2f}")

p_val_diff = adfuller(train_diff)[1]
print(f"Q5 p-value: {p_val_diff:.2f}")

model = ARIMA(train_diff, order=(1, 0, 1))
model_fit = model.fit()
print(f"Q6 AIC: {model_fit.aic:.2f}")

forecast_diff = model_fit.forecast(steps=10)
forecast = train.iloc[-1] + forecast_diff.cumsum()
mse = mean_squared_error(test, forecast)
print(f"Q7 MSE: {round(mse)}")