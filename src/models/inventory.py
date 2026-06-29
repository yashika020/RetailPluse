import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

print("Loading inventory data...")

# Load data
inventory_df = pd.read_csv('data/raw/inventory_data.csv')
sales_df = pd.read_csv('data/raw/sales_data.csv')

print(f"Products: {len(inventory_df)}")

# =====================
# CALCULATE DAILY SALES
# =====================
print("Calculating average daily sales...")

avg_daily_sales = sales_df.groupby('product')['quantity'].mean().reset_index()
avg_daily_sales.columns = ['product', 'avg_daily_sales']

# Merge with inventory
inventory_df = inventory_df.merge(avg_daily_sales, on='product')

# =====================
# INVENTORY METRICS
# =====================
print("Calculating inventory metrics...")

# Days of stock remaining
inventory_df['days_of_stock'] = (
    inventory_df['current_stock'] / inventory_df['avg_daily_sales']
).round(1)

# Status
def get_status(row):
    if row['current_stock'] <= row['reorder_point']:
        return 'CRITICAL'
    elif row['days_of_stock'] < 7:
        return 'LOW'
    elif row['days_of_stock'] > 30:
        return 'OVERSTOCK'
    else:
        return 'OPTIMAL'

inventory_df['status'] = inventory_df.apply(get_status, axis=1)

# Reorder quantity
inventory_df['reorder_quantity'] = (
    inventory_df['max_stock'] - inventory_df['current_stock']
).clip(lower=0)

# Reorder cost
inventory_df['reorder_cost'] = (
    inventory_df['reorder_quantity'] * inventory_df['unit_cost']
).round(2)

print("\nInventory Status Report:")
print(inventory_df[['product', 'current_stock', 
                      'days_of_stock', 'status']].to_string(index=False))

# =====================
# CHARTS
# =====================
print("\nGenerating charts...")

# Chart 1 - Stock Levels
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Inventory Optimization Dashboard', fontsize=16)

# Current Stock vs Reorder Point
ax1 = axes[0, 0]
x = range(len(inventory_df))
ax1.bar(x, inventory_df['current_stock'], 
        label='Current Stock', color='steelblue', alpha=0.7)
ax1.bar(x, inventory_df['reorder_point'], 
        label='Reorder Point', color='red', alpha=0.5)
ax1.set_xticks(x)
ax1.set_xticklabels(inventory_df['product'], rotation=45)
ax1.set_title('Current Stock vs Reorder Point')
ax1.set_ylabel('Units')
ax1.legend()

# Days of Stock Remaining
ax2 = axes[0, 1]
colors = ['red' if s == 'CRITICAL' else 
          'orange' if s == 'LOW' else 
          'purple' if s == 'OVERSTOCK' else 
          'green' for s in inventory_df['status']]
ax2.bar(inventory_df['product'], 
        inventory_df['days_of_stock'],
        color=colors)
ax2.set_title('Days of Stock Remaining')
ax2.set_ylabel('Days')
ax2.set_xticklabels(inventory_df['product'], rotation=45)

# Status Distribution
ax3 = axes[1, 0]
status_counts = inventory_df['status'].value_counts()
colors_pie = ['red', 'orange', 'green', 'purple']
ax3.pie(status_counts.values,
        labels=status_counts.index,
        autopct='%1.1f%%',
        colors=colors_pie[:len(status_counts)])
ax3.set_title('Inventory Status Distribution')

# Reorder Cost
ax4 = axes[1, 1]
ax4.bar(inventory_df['product'],
        inventory_df['reorder_cost'],
        color='steelblue')
ax4.set_title('Reorder Cost per Product')
ax4.set_ylabel('Cost (Rs)')
ax4.set_xticklabels(inventory_df['product'], rotation=45)

plt.tight_layout()
plt.savefig('data/processed/inventory_dashboard.png')
plt.show()
print("Inventory dashboard saved!")

# =====================
# SAVE RESULTS
# =====================
inventory_df.to_csv('data/processed/inventory_optimized.csv', index=False)
print("Optimized inventory saved!")

# Summary
print("\nInventory Summary:")
print(f"Total Products    : {len(inventory_df)}")
print(f"Critical Stock    : {len(inventory_df[inventory_df['status']=='CRITICAL'])}")
print(f"Low Stock         : {len(inventory_df[inventory_df['status']=='LOW'])}")
print(f"Optimal Stock     : {len(inventory_df[inventory_df['status']=='OPTIMAL'])}")
print(f"Overstock         : {len(inventory_df[inventory_df['status']=='OVERSTOCK'])}")
print(f"Total Reorder Cost: Rs {inventory_df['reorder_cost'].sum():,.2f}")
print("\nInventory Optimization Complete!") 
