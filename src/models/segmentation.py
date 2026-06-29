import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Loading customer data...")

# Load data
customer_df = pd.read_csv('data/raw/customer_data.csv')
print(f"Total customers: {len(customer_df)}")

# =====================
# PREPARE RFM DATA
# =====================
print("Preparing RFM features...")

rfm_df = customer_df[[
    'customer_id',
    'last_purchase_days',  # Recency
    'total_purchases',     # Frequency
    'total_spent'          # Monetary
]].copy()

rfm_df.columns = ['customer_id', 'Recency', 'Frequency', 'Monetary']

print("RFM Data Sample:")
print(rfm_df.head())

# =====================
# SCALE DATA
# =====================
print("Scaling data...")

scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm_df[['Recency', 'Frequency', 'Monetary']])

# =====================
# FIND BEST K
# =====================
print("Finding best number of clusters...")

inertias = []
k_range = range(2, 10)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(rfm_scaled)
    inertias.append(kmeans.inertia_)

# Elbow Chart
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertias, marker='o', color='blue', linewidth=2)
plt.title('Elbow Method - Finding Best K')
plt.xlabel('Number of Clusters')
plt.ylabel('Inertia')
plt.tight_layout()
plt.savefig('data/processed/elbow_chart.png')
plt.show()
print("Elbow chart saved!")

# =====================
# TRAIN KMEANS (K=5)
# =====================
print("Training KMeans with k=5...")

kmeans = KMeans(n_clusters=5, random_state=42)
rfm_df['Segment'] = kmeans.fit_predict(rfm_scaled)

# Segment names
segment_names = {
    0: 'Champions',
    1: 'Loyalists',
    2: 'At-Risk',
    3: 'New Users',
    4: 'Dormant'
}

rfm_df['Segment_Name'] = rfm_df['Segment'].map(segment_names)

# =====================
# RESULTS
# =====================
print("\nSegment Distribution:")
print(rfm_df['Segment_Name'].value_counts())

# Segment Chart
plt.figure(figsize=(8, 8))
segment_counts = rfm_df['Segment_Name'].value_counts()
colors = ['green', 'blue', 'orange', 'purple', 'red']
plt.pie(segment_counts.values,
        labels=segment_counts.index,
        colors=colors,
        autopct='%1.1f%%',
        startangle=90)
plt.title('Customer Segments Distribution')
plt.tight_layout()
plt.savefig('data/processed/segments.png')
plt.show()
print("Segments chart saved!")

# Save results
rfm_df.to_csv('data/processed/customer_segments.csv', index=False)
print("Customer segments saved -> customer_segments.csv")
print("Customer Segmentation Complete!")