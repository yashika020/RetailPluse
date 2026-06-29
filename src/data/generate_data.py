import pandas as pd
import numpy as np
import os
from datetime import datetime, timedelta

# Paths
RAW_DIR = 'data/raw'

# Random seed - same data every time
np.random.seed(42)

print("Generating data...")

# =====================
# 1. SALES DATA
# =====================
dates = [datetime(2025, 1, 1) + timedelta(days=i) for i in range(365)]

products = ['Rice', 'Dal', 'Flour', 'Sugar', 'Oil', 'Soap', 'Shampoo', 'Biscuit']

sales_data = []
for date in dates:
    for product in products:
        is_weekend = date.weekday() >= 5
        base_sales = np.random.randint(50, 200)
        weekend_boost = 50 if is_weekend else 0
        quantity = base_sales + weekend_boost + np.random.randint(-20, 20)
        price = np.random.uniform(20, 500)

        sales_data.append({
            'date': date.strftime('%Y-%m-%d'),
            'product': product,
            'quantity': max(0, quantity),
            'price': round(price, 2),
            'revenue': round(quantity * price, 2),
            'store_id': np.random.randint(1, 10)
        })

sales_df = pd.DataFrame(sales_data)
sales_df.to_csv(f'{RAW_DIR}/sales_data.csv', index=False)
print(f"Sales data ready! -> {len(sales_df)} rows")

# =====================
# 2. CUSTOMER DATA
# =====================
n_customers = 1000

customer_data = {
    'customer_id': range(1, n_customers + 1),
    'name': [f'Customer_{i}' for i in range(1, n_customers + 1)],
    'age': np.random.randint(18, 65, n_customers),
    'city': np.random.choice(['Mumbai', 'Delhi', 'Bangalore', 'Kota', 'Jaipur'], n_customers),
    'total_purchases': np.random.randint(1, 100, n_customers),
    'total_spent': np.random.uniform(500, 50000, n_customers).round(2),
    'last_purchase_days': np.random.randint(1, 365, n_customers),
    'is_churned': np.random.choice([0, 1], n_customers, p=[0.8, 0.2])
}

customer_df = pd.DataFrame(customer_data)
customer_df.to_csv(f'{RAW_DIR}/customer_data.csv', index=False)
print(f"Customer data ready! -> {len(customer_df)} rows")

# =====================
# 3. INVENTORY DATA
# =====================
inventory_data = {
    'product': products,
    'current_stock': np.random.randint(100, 1000, len(products)),
    'reorder_point': np.random.randint(50, 200, len(products)),
    'max_stock': np.random.randint(500, 2000, len(products)),
    'unit_cost': np.random.uniform(10, 300, len(products)).round(2)
}

inventory_df = pd.DataFrame(inventory_data)
inventory_df.to_csv(f'{RAW_DIR}/inventory_data.csv', index=False)
print(f"Inventory data ready! -> {len(inventory_df)} rows")

print("All data generated successfully!")
print(f"Location: {RAW_DIR}/")
