import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

print("Loading customer data...")

# Load data
customer_df = pd.read_csv('data/raw/customer_data.csv')
print(f"Total customers: {len(customer_df)}")
print(f"Churned customers: {customer_df['is_churned'].sum()}")

# =====================
# PREPARE DATA
# =====================
print("Preparing features...")

features = ['age', 'total_purchases', 'total_spent', 'last_purchase_days']
X = customer_df[features]
y = customer_df['is_churned']

print(f"Features used: {features}")

# =====================
# SCALE DATA
# =====================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# =====================
# TRAIN TEST SPLIT
# =====================
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

print(f"Training samples: {len(X_train)}")
print(f"Testing samples : {len(X_test)}")

# =====================
# TRAIN MODEL
# =====================
print("Training XGBoost model...")

model = XGBClassifier(
    n_estimators=100,
    max_depth=4,
    learning_rate=0.1,
    random_state=42
)

model.fit(X_train, y_train)
print("Model trained successfully!")

# =====================
# EVALUATE MODEL
# =====================
print("Evaluating model...")

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\nModel Accuracy: {accuracy*100:.1f}%")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, 
      target_names=['Active', 'Churned']))

# =====================
# FEATURE IMPORTANCE
# =====================
print("Generating feature importance chart...")

plt.figure(figsize=(8, 5))
importance_df = pd.DataFrame({
    'Feature': features,
    'Importance': model.feature_importances_
}).sort_values('Importance', ascending=True)

plt.barh(importance_df['Feature'], 
         importance_df['Importance'],
         color='steelblue')
plt.title('Churn Prediction - Feature Importance')
plt.xlabel('Importance Score')
plt.tight_layout()
plt.savefig('data/processed/churn_features.png')
plt.show()
print("Feature importance chart saved!")

# =====================
# CONFUSION MATRIX
# =====================
print("Generating confusion matrix...")

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))
plt.imshow(cm, cmap='Blues')
plt.colorbar()
plt.title('Confusion Matrix - Churn Prediction')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.xticks([0, 1], ['Active', 'Churned'])
plt.yticks([0, 1], ['Active', 'Churned'])

for i in range(2):
    for j in range(2):
        plt.text(j, i, str(cm[i][j]),
                ha='center', va='center',
                color='black', fontsize=14)

plt.tight_layout()
plt.savefig('data/processed/confusion_matrix.png')
plt.show()
print("Confusion matrix saved!")

# =====================
# PREDICT NEW CUSTOMER
# =====================
print("\nTesting on new customer...")

new_customer = pd.DataFrame({
    'age': [35],
    'total_purchases': [5],
    'total_spent': [2000],
    'last_purchase_days': [120]
})

new_scaled = scaler.transform(new_customer)
churn_prob = model.predict_proba(new_scaled)[0][1]

print(f"Churn Probability: {churn_prob*100:.1f}%")
if churn_prob > 0.5:
    print("WARNING: High churn risk - Send retention offer!")
else:
    print("Customer is safe - Low churn risk!")

print("\nChurn Prediction Model Complete!")