import pandas as pd
import matplotlib.pyplot as plt
import os

print("Loading data...")

# Load all data
sales_df = pd.read_csv('data/raw/sales_data.csv')
customer_df = pd.read_csv('data/raw/customer_data.csv')
inventory_df = pd.read_csv('data/raw/inventory_data.csv')

print("Data loaded successfully!")
print(f"Sales rows: {len(sales_df)}")
print(f"Customer rows: {len(customer_df)}")
print(f"Inventory rows: {len(inventory_df)}")

# =====================
# 1. TOP SELLING PRODUCTS
# =====================
print("\nAnalyzing top products...")

product_sales = sales_df.groupby('product')['quantity'].sum().sort_values(ascending=False)

plt.figure(figsize=(10, 5))
plt.bar(product_sales.index, product_sales.values, color='steelblue')
plt.title('Top Selling Products')
plt.xlabel('Product')
plt.ylabel('Total Quantity Sold')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('data/processed/top_products.png')
plt.show()
print("Chart 1 saved -> top_products.png")

# =====================
# 2. MONTHLY REVENUE
# =====================
print("\nAnalyzing monthly revenue...")

sales_df['date'] = pd.to_datetime(sales_df['date'])
sales_df['month'] = sales_df['date'].dt.strftime('%b')
sales_df['month_num'] = sales_df['date'].dt.month

monthly_revenue = sales_df.groupby(['month_num', 'month'])['revenue'].sum().reset_index()
monthly_revenue = monthly_revenue.sort_values('month_num')

plt.figure(figsize=(10, 5))
plt.plot(monthly_revenue['month'], monthly_revenue['revenue'], 
         marker='o', color='green', linewidth=2)
plt.title('Monthly Revenue Trend')
plt.xlabel('Month')
plt.ylabel('Total Revenue')
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('data/processed/monthly_revenue.png')
plt.show()
print("Chart 2 saved -> monthly_revenue.png")

# =====================
# 3. CUSTOMER AGE
# =====================
print("\nAnalyzing customer age...")

plt.figure(figsize=(10, 5))
plt.hist(customer_df['age'], bins=20, color='orange', edgecolor='black')
plt.title('Customer Age Distribution')
plt.xlabel('Age')
plt.ylabel('Number of Customers')
plt.tight_layout()
plt.savefig('data/processed/customer_age.png')
plt.show()
print("Chart 3 saved -> customer_age.png")

# =====================
# 4. CHURN RATE
# =====================
print("\nAnalyzing churn rate...")

churn_counts = customer_df['is_churned'].value_counts()
labels = ['Active', 'Churned']
colors = ['green', 'red']

plt.figure(figsize=(6, 6))
plt.pie(churn_counts.values, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=90)
plt.title('Customer Churn Rate')
plt.tight_layout()
plt.savefig('data/processed/churn_rate.png')
plt.show()
print("Chart 4 saved -> churn_rate.png")

print("\nEDA Complete!")
print("All charts saved in data/processed/")