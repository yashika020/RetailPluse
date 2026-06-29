import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

print("Loading sales data...")

# Load data
sales_df = pd.read_csv('data/raw/sales_data.csv')
sales_df['date'] = pd.to_datetime(sales_df['date'])

print("Data loaded successfully!")

# =====================
# PREPARE DATA
# =====================
print("Preparing data...")

# Sirf Rice ka forecast karenge pehle
rice_df = sales_df[sales_df['product'] == 'Rice'].copy()
rice_df = rice_df.groupby('date')['quantity'].sum().reset_index()
rice_df = rice_df.sort_values('date')

# Features banao
rice_df['day'] = rice_df['date'].dt.day
rice_df['month'] = rice_df['date'].dt.month
rice_df['weekday'] = rice_df['date'].dt.weekday
rice_df['day_of_year'] = rice_df['date'].dt.dayofyear

print(f"Total records: {len(rice_df)}")

# =====================
# TRAIN MODEL
# =====================
print("Training model...")

features = ['day', 'month', 'weekday', 'day_of_year']
X = rice_df[features]
y = rice_df['quantity']

# Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Model train karo
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")

# =====================
# EVALUATE MODEL
# =====================
print("Evaluating model...")

y_pred = model.predict(X_test)
mae = mean_absolute_error(y_test, y_pred)

print(f"Mean Absolute Error: {mae:.2f}")
print(f"Model Accuracy: {100 - (mae/y_test.mean()*100):.1f}%")

# =====================
# FORECAST NEXT 30 DAYS
# =====================
print("Forecasting next 30 days...")

last_date = rice_df['date'].max()
future_dates = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=30)

future_df = pd.DataFrame({
    'date': future_dates,
    'day': future_dates.day,
    'month': future_dates.month,
    'weekday': future_dates.weekday,
    'day_of_year': future_dates.dayofyear
})

future_predictions = model.predict(future_df[features])

# =====================
# PLOT RESULTS
# =====================
print("Generating forecast chart...")

plt.figure(figsize=(12, 6))

# Actual data
plt.plot(rice_df['date'][-60:], 
         rice_df['quantity'][-60:], 
         label='Actual Sales', 
         color='blue', linewidth=2)

# Forecast
plt.plot(future_dates, future_predictions, 
         label='Forecasted Sales', 
         color='red', linewidth=2, linestyle='--')

plt.title('Rice Sales Forecast - Next 30 Days')
plt.xlabel('Date')
plt.ylabel('Quantity Sold')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('data/processed/demand_forecast.png')
plt.show()

print("Forecast chart saved -> demand_forecast.png")
print("Demand Forecasting Complete!")
