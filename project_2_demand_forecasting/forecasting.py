import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import io
from statsmodels.tsa.holtwinters import ExponentialSmoothing
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding for ₹ symbol
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def setup_environment():
    """Create necessary directories and set plot styling."""
    os.makedirs('plots', exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("muted")

def format_inr(value):
    return f'Rs.{value:,.2f}'

def section_1_time_series_forecasting(df):
    """
    Perform Time Series Forecasting using Holt-Winters Exponential Smoothing.
    Focus on the highest revenue category.
    """
    print('\n' + '='*60)
    print('SECTION 1: DEMAND FORECASTING (HOLT-WINTERS)')
    print('='*60)
    
    # 1. Identify top category
    top_cat = df.groupby('category')['revenue'].sum().idxmax()
    print(f"Top Category identified for forecasting: {top_cat}")
    
    # 2. Filter data and aggregate daily volume (quantity)
    cat_df = df[df['category'] == top_cat]
    daily_sales = cat_df.groupby('order_date')['quantity'].sum().reset_index()
    daily_sales = daily_sales.set_index('order_date')
    daily_sales = daily_sales.asfreq('D', fill_value=0) # Fill missing days with 0
    
    # Let's resample to weekly to smooth out noise for better visualization and forecasting
    weekly_sales = daily_sales.resample('W').sum()
    
    # 3. Train-Test Split (Last 12 weeks for testing)
    train = weekly_sales.iloc[:-12]
    test = weekly_sales.iloc[-12:]
    
    # 4. Holt-Winters Model
    # Since fashion has strong seasonality, we use seasonal='add' and a seasonal period of 52 weeks
    # But since we have ~2.5 years of data, 52 weeks is appropriate.
    model = ExponentialSmoothing(
        train['quantity'], 
        trend='add', 
        seasonal='add', 
        seasonal_periods=52
    ).fit(optimized=True)
    
    # 5. Forecast
    forecast = model.forecast(steps=len(test) + 12) # Forecast test period + next 12 weeks
    
    # 6. Plotting
    plt.figure(figsize=(14, 7))
    plt.plot(train.index, train['quantity'], label='Training Data')
    plt.plot(test.index, test['quantity'], label='Actual (Test Data)', color='orange')
    
    # Plot forecast for test period
    test_forecast = forecast[:len(test)]
    plt.plot(test_forecast.index, test_forecast, label='Forecast (Test Period)', color='green', linestyle='--')
    
    # Plot future forecast
    future_forecast = forecast[len(test):]
    plt.plot(future_forecast.index, future_forecast, label='Future Forecast (Next 12 Weeks)', color='red', linestyle='--')
    
    plt.title(f'Weekly Demand Forecast for {top_cat} (Holt-Winters)', fontsize=14)
    plt.xlabel('Date')
    plt.ylabel('Units Sold')
    plt.legend()
    plt.tight_layout()
    plt.savefig('plots/1_demand_forecast.png', dpi=300)
    plt.close()
    
    # Calculate RMSE on test set
    rmse = np.sqrt(np.mean((test['quantity'] - test_forecast)**2))
    print(f"Forecast RMSE (Weekly Units): {rmse:.2f}")
    print("Forecast plot saved to plots/1_demand_forecast.png")
    
    return top_cat

def section_2_inventory_optimization(df, category):
    """
    Calculate Inventory Optimization metrics (Safety Stock, ROP, EOQ) 
    for the top 5 products in the chosen category.
    """
    print('\n' + '='*60)
    print('SECTION 2: INVENTORY OPTIMIZATION')
    print('='*60)
    
    # Filter to the chosen category
    cat_df = df[df['category'] == category]
    
    # Find top 5 products by total quantity sold
    top_products = cat_df.groupby('product_name')['quantity'].sum().nlargest(5).index
    
    results = []
    
    # Assumptions for the business (ElixirIQ simulation)
    # Lead time: how long it takes from supplier to warehouse (days)
    avg_lead_time = 14
    max_lead_time = 21
    
    # Holding cost percentage (annual) -> cost of storing items
    holding_cost_pct = 0.20
    
    # Fixed ordering cost (Rs. per order placed to supplier)
    ordering_cost = 5000 
    
    for product in top_products:
        prod_df = cat_df[cat_df['product_name'] == product]
        
        # Daily sales aggregation
        daily = prod_df.groupby('order_date')['quantity'].sum()
        
        # If there are missing days between min and max order date, fill with 0
        idx = pd.date_range(start=daily.index.min(), end=daily.index.max())
        daily = daily.reindex(idx, fill_value=0)
        
        avg_daily_sales = daily.mean()
        max_daily_sales = daily.max()
        
        # 1. Safety Stock
        # Formula: (Max Daily Sales x Max Lead Time) - (Avg Daily Sales x Avg Lead Time)
        safety_stock = (max_daily_sales * max_lead_time) - (avg_daily_sales * avg_lead_time)
        safety_stock = max(0, int(np.ceil(safety_stock)))
        
        # 2. Reorder Point (ROP)
        # Formula: (Avg Daily Sales x Avg Lead Time) + Safety Stock
        rop = int(np.ceil((avg_daily_sales * avg_lead_time) + safety_stock))
        
        # 3. Economic Order Quantity (EOQ)
        # Formula: sqrt((2 * Annual Demand * Ordering Cost) / Annual Holding Cost per unit)
        annual_demand = avg_daily_sales * 365
        avg_unit_cost = prod_df['cost_price'].mean()
        annual_holding_cost = avg_unit_cost * holding_cost_pct
        
        eoq = np.sqrt((2 * annual_demand * ordering_cost) / annual_holding_cost)
        eoq = int(np.ceil(eoq))
        
        results.append({
            'Product': product,
            'Avg Daily Demand': round(avg_daily_sales, 2),
            'Max Daily Demand': max_daily_sales,
            'Avg Unit Cost': avg_unit_cost,
            'Safety Stock': safety_stock,
            'Reorder Point (ROP)': rop,
            'Optimal Order Qty (EOQ)': eoq
        })
    
    # Create DataFrame and print
    inv_df = pd.DataFrame(results)
    print(f"\nInventory Policies for Top 5 '{category}' Products:\n")
    print(inv_df.to_string(index=False))
    
    # Plotting EOQ vs ROP comparison
    plt.figure(figsize=(12, 6))
    x = np.arange(len(inv_df['Product']))
    width = 0.35
    
    plt.bar(x - width/2, inv_df['Reorder Point (ROP)'], width, label='Reorder Point (ROP)', color='#1f77b4')
    plt.bar(x + width/2, inv_df['Optimal Order Qty (EOQ)'], width, label='Optimal Order Qty (EOQ)', color='#ff7f0e')
    
    plt.xlabel('Product')
    plt.ylabel('Units')
    plt.title('Reorder Point vs Optimal Order Quantity for Top Products', fontsize=14)
    plt.xticks(x, inv_df['Product'], rotation=45, ha='right')
    plt.legend()
    plt.tight_layout()
    plt.savefig('plots/2_inventory_policy.png', dpi=300)
    plt.close()
    
    print("\nInventory policy plot saved to plots/2_inventory_policy.png")

def main():
    setup_environment()
    
    # Load dataset
    data_path = '../data/fashion_retail_sales.csv'
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}. Please run generate_dataset.py first.")
        return
        
    print("Loading data...")
    df = pd.read_csv(data_path, parse_dates=['order_date'])
    
    # Section 1: Demand Forecasting
    top_cat = section_1_time_series_forecasting(df)
    
    # Section 2: Inventory Optimization
    section_2_inventory_optimization(df, top_cat)
    
    print('\n' + '='*60)
    print("Project 2 Analysis Complete.")

if __name__ == '__main__':
    main()
