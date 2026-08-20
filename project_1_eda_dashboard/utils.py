import pandas as pd
import streamlit as st

@st.cache_data
def load_data():
    """
    Loads fashion retail sales data and parses dates.
    Caches the data to improve dashboard performance.
    """
    try:
        df = pd.read_csv('../data/fashion_retail_sales.csv', parse_dates=['order_date'])
    except Exception as e:
        st.error(f"Error loading data: {e}")
        df = pd.DataFrame()
    return df

def format_inr(value):
    """Formats number as ₹ with commas (Indian numbering system)."""
    try:
        value = int(value)
    except (ValueError, TypeError):
        return f"₹{value}"
        
    s = str(value)
    if len(s) <= 3:
        return f"₹{s}"
    
    last_three = s[-3:]
    other_numbers = s[:-3]
    
    if len(other_numbers) > 0:
        other_numbers = ",".join([other_numbers[max(0, i-2):i] for i in range(len(other_numbers), 0, -2)][::-1])
        return f"₹{other_numbers},{last_three}"
    return f"₹{last_three}"

def format_lakhs(value):
    """Formats as ₹X.XX L for lakhs, ₹X.XX Cr for crores."""
    try:
        value = float(value)
    except (ValueError, TypeError):
        return f"₹{value}"
        
    if value >= 10000000:
        return f"₹{value/10000000:.2f} Cr"
    elif value >= 100000:
        return f"₹{value/100000:.2f} L"
    else:
        return format_inr(round(value))

def calculate_kpis(df):
    """
    Calculates key performance indicators for the given dataframe.
    Returns: dict with total_revenue, total_orders, avg_order_value, return_rate, profit_margin, total_customers
    """
    if df.empty:
        return {
            'total_revenue': 0, 'total_orders': 0, 'avg_order_value': 0,
            'return_rate': 0, 'profit_margin': 0, 'total_customers': 0
        }
        
    total_revenue = df['revenue'].sum() if 'revenue' in df.columns else 0
    total_orders = df['order_id'].nunique() if 'order_id' in df.columns else 0
    avg_order_value = total_revenue / total_orders if total_orders > 0 else 0
    
    return_rate = 0
    if 'return_flag' in df.columns:
        return_rate = df['return_flag'].mean() * 100
        
    profit_margin = 0
    if 'profit' in df.columns and total_revenue > 0:
        profit_margin = (df['profit'].sum() / total_revenue) * 100
        
    total_customers = df['customer_id'].nunique() if 'customer_id' in df.columns else 0
    
    return {
        'total_revenue': total_revenue,
        'total_orders': total_orders,
        'avg_order_value': avg_order_value,
        'return_rate': return_rate,
        'profit_margin': profit_margin,
        'total_customers': total_customers
    }

def filter_data(df, date_range, channels, categories, regions):
    """Applies sidebar filters and returns filtered dataframe."""
    filtered_df = df.copy()
    
    if date_range and len(date_range) == 2:
        start_date, end_date = date_range
        start_date = pd.to_datetime(start_date)
        end_date = pd.to_datetime(end_date)
        filtered_df = filtered_df[(filtered_df['order_date'] >= start_date) & (filtered_df['order_date'] <= end_date)]
        
    if channels:
        filtered_df = filtered_df[filtered_df['channel'].isin(channels)]
        
    if categories:
        filtered_df = filtered_df[filtered_df['category'].isin(categories)]
        
    if regions:
        filtered_df = filtered_df[filtered_df['region'].isin(regions)]
        
    return filtered_df
