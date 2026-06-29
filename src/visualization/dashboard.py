import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

# =====================
# PAGE CONFIG
# =====================
st.set_page_config(
    page_title="RetailPulse Analytics",
    page_icon="🛒",
    layout="wide"
)

# =====================
# LOAD DATA
# =====================
@st.cache_data
def load_data():
    sales_df = pd.read_csv('data/raw/sales_data.csv')
    customer_df = pd.read_csv('data/raw/customer_data.csv')
    inventory_df = pd.read_csv('data/raw/inventory_data.csv')
    sales_df['date'] = pd.to_datetime(sales_df['date'])
    return sales_df, customer_df, inventory_df

sales_df, customer_df, inventory_df = load_data()

# =====================
# SIDEBAR
# =====================
st.sidebar.image("https://img.icons8.com/color/96/shopping-cart.png", width=80)
st.sidebar.title("RetailPulse")
st.sidebar.markdown("AI Analytics Platform")

page = st.sidebar.selectbox(
    "Navigation",
    ["Overview", "Demand Forecast", 
     "Customer Segments", "Churn Prediction",
     "Inventory"]
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Total Customers:** {len(customer_df):,}")
st.sidebar.markdown(f"**Total Products:** {len(inventory_df)}")
st.sidebar.markdown(f"**Sales Records:** {len(sales_df):,}")

# =====================
# PAGE 1 - OVERVIEW
# =====================
if page == "Overview":
    st.title("🛒 RetailPulse - Analytics Overview")
    st.markdown("---")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    total_revenue = sales_df['revenue'].sum()
    total_customers = len(customer_df)
    churn_rate = customer_df['is_churned'].mean() * 100
    avg_order = sales_df['revenue'].mean()

    col1.metric("Total Revenue", f"Rs {total_revenue:,.0f}", "+12.4%")
    col2.metric("Total Customers", f"{total_customers:,}", "+5.2%")
    col3.metric("Churn Rate", f"{churn_rate:.1f}%", "-2.1%")
    col4.metric("Avg Order Value", f"Rs {avg_order:,.0f}", "+3.8%")

    st.markdown("---")

    # Revenue Trend
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Monthly Revenue Trend")
        monthly = sales_df.groupby(
            sales_df['date'].dt.strftime('%Y-%m')
        )['revenue'].sum().reset_index()
        monthly.columns = ['Month', 'Revenue']
        fig = px.line(monthly, x='Month', y='Revenue',
                      markers=True, color_discrete_sequence=['#00e5a0'])
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Top Selling Products")
        product_sales = sales_df.groupby('product')['quantity'].sum().reset_index()
        product_sales = product_sales.sort_values('quantity', ascending=False)
        fig = px.bar(product_sales, x='product', y='quantity',
                     color='quantity', color_continuous_scale='Blues')
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0)')
        st.plotly_chart(fig, use_container_width=True)

# =====================
# PAGE 2 - DEMAND FORECAST
# =====================
elif page == "Demand Forecast":
    st.title("📈 Demand Forecasting")
    st.markdown("---")

    product = st.selectbox("Select Product", sales_df['product'].unique())
    forecast_days = st.slider("Forecast Days", 7, 60, 30)

    # Prepare data
    product_df = sales_df[sales_df['product'] == product].copy()
    product_df = product_df.groupby('date')['quantity'].sum().reset_index()
    product_df = product_df.sort_values('date')

    # Features
    product_df['day'] = product_df['date'].dt.day
    product_df['month'] = product_df['date'].dt.month
    product_df['weekday'] = product_df['date'].dt.weekday
    product_df['day_of_year'] = product_df['date'].dt.dayofyear

    features = ['day', 'month', 'weekday', 'day_of_year']
    model = LinearRegression()
    model.fit(product_df[features], product_df['quantity'])

    # Future dates
    last_date = product_df['date'].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(days=1),
        periods=forecast_days
    )

    future_df = pd.DataFrame({
        'date': future_dates,
        'day': future_dates.day,
        'month': future_dates.month,
        'weekday': future_dates.weekday,
        'day_of_year': future_dates.dayofyear
    })

    predictions = model.predict(future_df[features])

    # Plot
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=product_df['date'][-60:],
        y=product_df['quantity'][-60:],
        name='Actual Sales',
        line=dict(color='blue', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=future_dates,
        y=predictions,
        name='Forecast',
        line=dict(color='red', width=2, dash='dash')
    ))
    fig.update_layout(
        title=f'{product} Sales Forecast - Next {forecast_days} Days',
        xaxis_title='Date',
        yaxis_title='Quantity'
    )
    st.plotly_chart(fig, use_container_width=True)

    # Stats
    col1, col2, col3 = st.columns(3)
    col1.metric("Avg Predicted Daily Sales", f"{predictions.mean():.0f} units")
    col2.metric("Max Predicted Sales", f"{predictions.max():.0f} units")
    col3.metric("Min Predicted Sales", f"{predictions.min():.0f} units")

# =====================
# PAGE 3 - SEGMENTS
# =====================
elif page == "Customer Segments":
    st.title("👥 Customer Segmentation")
    st.markdown("---")

    # RFM
    rfm_df = customer_df[[
        'customer_id', 'last_purchase_days',
        'total_purchases', 'total_spent'
    ]].copy()
    rfm_df.columns = ['customer_id', 'Recency', 'Frequency', 'Monetary']

    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(
        rfm_df[['Recency', 'Frequency', 'Monetary']]
    )

    kmeans = KMeans(n_clusters=5, random_state=42)
    rfm_df['Segment'] = kmeans.fit_predict(rfm_scaled)

    segment_names = {
        0: 'Champions', 1: 'Loyalists',
        2: 'At-Risk', 3: 'New Users', 4: 'Dormant'
    }
    rfm_df['Segment_Name'] = rfm_df['Segment'].map(segment_names)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Segment Distribution")
        seg_counts = rfm_df['Segment_Name'].value_counts().reset_index()
        seg_counts.columns = ['Segment', 'Count']
        fig = px.pie(seg_counts, values='Count', names='Segment',
                     color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("RFM Analysis")
        fig = px.scatter(rfm_df, x='Recency', y='Monetary',
                         color='Segment_Name', size='Frequency',
                         color_discrete_sequence=px.colors.qualitative.Set2)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Segment Details")
    seg_summary = rfm_df.groupby('Segment_Name').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': 'mean',
        'customer_id': 'count'
    }).round(2)
    seg_summary.columns = ['Avg Recency', 'Avg Frequency',
                            'Avg Monetary', 'Count']
    st.dataframe(seg_summary, use_container_width=True)

# =====================
# PAGE 4 - CHURN
# =====================
elif page == "Churn Prediction":
    st.title("⚡ Churn Prediction")
    st.markdown("---")

    # Train model
    features = ['age', 'total_purchases', 'total_spent', 'last_purchase_days']
    X = customer_df[features]
    y = customer_df['is_churned']

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    model = XGBClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)

    # KPIs
    col1, col2, col3 = st.columns(3)
    col1.metric("Model Accuracy", f"{accuracy*100:.1f}%")
    col2.metric("High Risk Customers",
                f"{(model.predict(X_scaled)==1).sum():,}")
    col3.metric("Churn Rate",
                f"{customer_df['is_churned'].mean()*100:.1f}%")

    st.markdown("---")

    # Predict new customer
    st.subheader("Predict Churn for New Customer")

    col1, col2 = st.columns(2)
    with col1:
        age = st.slider("Age", 18, 65, 35)
        purchases = st.slider("Total Purchases", 1, 100, 10)
    with col2:
        spent = st.slider("Total Spent (Rs)", 500, 50000, 5000)
        last_days = st.slider("Days Since Last Purchase", 1, 365, 30)

    if st.button("Predict Churn Risk"):
        new_customer = scaler.transform([[age, purchases, spent, last_days]])
        prob = model.predict_proba(new_customer)[0][1]

        if prob > 0.7:
            st.error(f"HIGH RISK! Churn Probability: {prob*100:.1f}%")
            st.warning("Action: Send retention offer immediately!")
        elif prob > 0.4:
            st.warning(f"MEDIUM RISK! Churn Probability: {prob*100:.1f}%")
            st.info("Action: Send discount coupon!")
        else:
            st.success(f"LOW RISK! Churn Probability: {prob*100:.1f}%")
            st.info("Action: Customer is safe!")

# =====================
# PAGE 5 - INVENTORY
# =====================
elif page == "Inventory":
    st.title("📦 Inventory Optimization")
    st.markdown("---")

    avg_daily = sales_df.groupby('product')['quantity'].mean().reset_index()
    avg_daily.columns = ['product', 'avg_daily_sales']
    inv_df = inventory_df.merge(avg_daily, on='product')
    inv_df['days_of_stock'] = (
        inv_df['current_stock'] / inv_df['avg_daily_sales']
    ).round(1)

    def get_status(row):
        if row['current_stock'] <= row['reorder_point']:
            return 'CRITICAL'
        elif row['days_of_stock'] < 7:
            return 'LOW'
        elif row['days_of_stock'] > 30:
            return 'OVERSTOCK'
        else:
            return 'OPTIMAL'

    inv_df['status'] = inv_df.apply(get_status, axis=1)

    # KPIs
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Products", len(inv_df))
    col2.metric("Critical", len(inv_df[inv_df['status']=='CRITICAL']))
    col3.metric("Low Stock", len(inv_df[inv_df['status']=='LOW']))
    col4.metric("Optimal", len(inv_df[inv_df['status']=='OPTIMAL']))

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Stock Levels")
        fig = px.bar(inv_df, x='product',
                     y=['current_stock', 'reorder_point'],
                     barmode='group',
                     color_discrete_sequence=['steelblue', 'red'])
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Days of Stock Remaining")
        colors = ['red' if s == 'CRITICAL' else
                  'orange' if s == 'LOW' else
                  'purple' if s == 'OVERSTOCK' else
                  'green' for s in inv_df['status']]
        fig = px.bar(inv_df, x='product', y='days_of_stock',
                     color='status',
                     color_discrete_map={
                         'CRITICAL': 'red',
                         'LOW': 'orange',
                         'OPTIMAL': 'green',
                         'OVERSTOCK': 'purple'
                     })
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Inventory Details")
    st.dataframe(inv_df[['product', 'current_stock',
                          'reorder_point', 'days_of_stock',
                          'status']],
                 use_container_width=True)
