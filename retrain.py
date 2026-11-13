import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
import joblib

# 1. Load the raw historical data that we know exists
CSV_PATH = 'data/raw/historical.csv'
df = pd.read_csv(CSV_PATH)

# 2. Keep only the columns we need and RENAME them to match the dashboard exactly
df = df[['us_aqi', 'pm2_5', 'pm10']].dropna()
df = df.rename(columns={'us_aqi': 'aqi', 'pm2_5': 'pm25', 'pm10': 'pm10'})

# 3. Feature Engineering: Shift the AQI by 1 day to train for "Tomorrow"
df['tomorrow_aqi'] = df['aqi'].shift(-1)
df = df.dropna()

# 4. Define Inputs (X) and Output (y)
X = df[['aqi', 'pm25', 'pm10']]
y = df['tomorrow_aqi']

# 5. Train the NEW Algorithm (Ridge Regression)
print("Training new Ridge Regression model...")
model = Ridge(alpha=1.0)
model.fit(X, y)

# 6. Check the accuracy
predictions = model.predict(X)
mae = mean_absolute_error(y, predictions)
print(f"New Model MAE: {mae:.2f}")

# 7. Overwrite the old Random Forest model
joblib.dump(model, 'models/rf_aqi_model.joblib')
print("Success! Advanced model saved.")