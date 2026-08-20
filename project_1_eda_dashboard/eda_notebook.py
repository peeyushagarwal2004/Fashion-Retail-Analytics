import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving plots without display
import matplotlib.pyplot as plt
import seaborn as sns
import os
import sys
import io
import matplotlib.ticker as ticker

# Fix Windows console encoding for ₹ symbol
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def setup_environment():
    """Create necessary directories and set plot styling."""
    os.makedirs('plots', exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    # fallback for older matplotlib versions: plt.style.use('seaborn-whitegrid')
    sns.set_palette("muted")

def format_inr(value):
    """Format number as INR string."""
    return f'Rs.{value:,.2f}'

def inr_formatter(x, pos):
    """Matplotlib ticker formatter for INR."""
    if x >= 1e7:
        return f'₹{x*1e-7:.1f}Cr'
    elif x >= 1e5:
        return f'₹{x*1e-5:.1f}L'
    elif x >= 1e3:
        return f'₹{x*1e-3:.1f}K'
    else:
        return f'₹{x:.0f}'

def load_data(filepath):
    """Load and preprocess the dataset."""
    try:
        df = pd.read_csv(filepath)
        df['order_date'] = pd.to_datetime(df['order_date'])
        # Add year, month, quarter, year_month columns for time-series analysis
        df['year'] = df['order_date'].dt.year
        df['month'] = df['order_date'].dt.month
        df['quarter'] = df['order_date'].dt.quarter
        df['year_month'] = df['order_date'].dt.to_period('M').astype(str)
        df['day_of_week'] = df['order_date'].dt.day_name()
        
        # Ensure profit margin is calculated
        if 'profit_margin' not in df.columns:
            df['profit_margin'] = (df['profit'] / df['revenue']) * 100
            
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        return None

def section_1_data_quality(df):
    print('\n' + '='*60)
    print('SECTION 1: DATA QUALITY AUDIT')
    print('='*60)
    
    print(f"Dataset Shape: {df.shape[0]} rows, {df.shape[1]} columns")
    print("\nData Types:")
    print(df.dtypes)
    
    missing_values = df.isnull().sum()
    print("\nMissing Values:")
    print(missing_values[missing_values > 0] if missing_values.sum() > 0 else "No missing values found.")
    
    print(f"\nDuplicate Rows: {df.duplicated().sum()}")
    
    print("\nBasic Statistics for Numeric Columns:")
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    print(df[numeric_cols].describe().round(2))

def section_2_revenue_analysis(df):
    print('\n' + '='*60)
    print('SECTION 2: REVENUE ANALYSIS')
    print('='*60)
    
    # 2.1 Monthly revenue trend line chart
    plt.figure(figsize=(12, 6))
    monthly_revenue = df.groupby('year_month')['revenue'].sum().reset_index()
    ax = sns.lineplot(data=monthly_revenue, x='year_month', y='revenue', marker='o')
    plt.title('Monthly Revenue Trend', fontsize=16)
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    plt.xticks(rotation=45)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    plt.tight_layout()
    plt.savefig('plots/2_1_monthly_revenue_trend.png')
    plt.close()
    
    # 2.2 Quarterly revenue bar chart
    plt.figure(figsize=(12, 6))
    quarterly_rev = df.groupby(['year', 'quarter'])['revenue'].sum().reset_index()
    quarterly_rev['quarter_str'] = quarterly_rev['year'].astype(str) + '-Q' + quarterly_rev['quarter'].astype(str)
    ax = sns.barplot(data=quarterly_rev, x='quarter_str', y='revenue', color='skyblue')
    plt.title('Quarterly Revenue', fontsize=16)
    plt.xlabel('Quarter', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    # Add value annotations
    for i, v in enumerate(quarterly_rev['revenue']):
        ax.text(i, v, inr_formatter(v, None), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('plots/2_2_quarterly_revenue.png')
    plt.close()
    
    # 2.3 Cumulative revenue growth curve
    plt.figure(figsize=(12, 6))
    daily_rev = df.groupby('order_date')['revenue'].sum().reset_index().sort_values('order_date')
    daily_rev['cumulative_revenue'] = daily_rev['revenue'].cumsum()
    ax = sns.lineplot(data=daily_rev, x='order_date', y='cumulative_revenue')
    plt.title('Cumulative Revenue Growth', fontsize=16)
    plt.xlabel('Date', fontsize=12)
    plt.ylabel('Cumulative Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    plt.tight_layout()
    plt.savefig('plots/2_3_cumulative_revenue.png')
    plt.close()
    
    total_rev = df['revenue'].sum()
    print(f"Key Insight: Total Revenue generated is {format_inr(total_rev)}")

def section_3_category_performance(df):
    print('\n' + '='*60)
    print('SECTION 3: CATEGORY PERFORMANCE')
    print('='*60)
    
    cat_summary = df.groupby('category').agg(
        total_revenue=('revenue', 'sum'),
        total_profit=('profit', 'sum'),
        total_units=('quantity', 'sum'),
        order_count=('order_id', 'nunique')
    ).reset_index()
    cat_summary['profit_margin'] = (cat_summary['total_profit'] / cat_summary['total_revenue']) * 100
    cat_summary['aov'] = cat_summary['total_revenue'] / cat_summary['order_count']
    cat_summary = cat_summary.sort_values('total_revenue', ascending=False)
    
    # 3.1 Revenue by category
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=cat_summary, y='category', x='total_revenue', color='coral')
    plt.title('Revenue by Category', fontsize=16)
    plt.xlabel('Revenue (INR)', fontsize=12)
    plt.ylabel('Category', fontsize=12)
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    # Annotations
    for i, v in enumerate(cat_summary['total_revenue']):
        ax.text(v, i, f' {inr_formatter(v, None)}', va='center')
    plt.tight_layout()
    plt.savefig('plots/3_1_revenue_by_category.png')
    plt.close()
    
    # 3.2 Profit margin by category
    plt.figure(figsize=(12, 6))
    pm_sorted = cat_summary.sort_values('profit_margin', ascending=False)
    ax = sns.barplot(data=pm_sorted, x='category', y='profit_margin', color='lightgreen')
    plt.title('Profit Margin (%) by Category', fontsize=16)
    plt.xlabel('Category', fontsize=12)
    plt.ylabel('Profit Margin (%)', fontsize=12)
    for i, v in enumerate(pm_sorted['profit_margin']):
        ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('plots/3_2_profit_margin_by_category.png')
    plt.close()
    
    # 3.3 AOV & Units
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    sns.barplot(data=cat_summary.sort_values('aov', ascending=False), x='category', y='aov', ax=ax1, color='lightblue')
    ax1.set_title('Average Order Value by Category')
    ax1.set_xticklabels(ax1.get_xticklabels(), rotation=45)
    ax1.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    
    sns.barplot(data=cat_summary.sort_values('total_units', ascending=False), x='category', y='total_units', ax=ax2, color='plum')
    ax2.set_title('Units Sold by Category')
    ax2.set_xticklabels(ax2.get_xticklabels(), rotation=45)
    
    plt.tight_layout()
    plt.savefig('plots/3_3_aov_and_units_by_category.png')
    plt.close()
    
    top_cat = cat_summary.iloc[0]
    print(f"Key Insight: Top category by revenue is {top_cat['category']} ({format_inr(top_cat['total_revenue'])}).")

def section_4_channel_deep_dive(df):
    print('\n' + '='*60)
    print('SECTION 4: CHANNEL DEEP-DIVE')
    print('='*60)
    
    channel_summary = df.groupby('channel').agg(
        revenue=('revenue', 'sum'),
        avg_discount=('discount_pct', 'mean'),
        profit=('profit', 'sum')
    ).reset_index()
    channel_summary['profit_margin'] = (channel_summary['profit'] / channel_summary['revenue']) * 100
    
    # Return rate
    total_orders = df.groupby('channel')['order_id'].nunique()
    returned_orders = df[df['return_flag'] == 1].groupby('channel')['order_id'].nunique()
    return_rate = (returned_orders / total_orders * 100).fillna(0).reset_index(name='return_rate')
    channel_summary = channel_summary.merge(return_rate, on='channel', how='left')
    
    # 4.1 Revenue split pie chart
    plt.figure(figsize=(8, 8))
    plt.pie(channel_summary['revenue'], labels=channel_summary['channel'], autopct='%1.1f%%', startangle=140, colors=sns.color_palette('pastel'))
    plt.title('Revenue Split by Channel', fontsize=16)
    plt.savefig('plots/4_1_revenue_split_by_channel.png')
    plt.close()
    
    # 4.2 Avg discount, return rate, profit margin
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    sns.barplot(data=channel_summary, x='channel', y='avg_discount', ax=axes[0], color='lightsteelblue')
    axes[0].set_title('Avg Discount (%) by Channel')
    for i, v in enumerate(channel_summary['avg_discount']):
        axes[0].text(i, v, f'{v:.1f}%', ha='center', va='bottom')
        
    sns.barplot(data=channel_summary, x='channel', y='return_rate', ax=axes[1], color='lightcoral')
    axes[1].set_title('Return Rate (%) by Channel')
    for i, v in enumerate(channel_summary['return_rate']):
        axes[1].text(i, v, f'{v:.1f}%', ha='center', va='bottom')
        
    sns.barplot(data=channel_summary, x='channel', y='profit_margin', ax=axes[2], color='mediumaquamarine')
    axes[2].set_title('Profit Margin (%) by Channel')
    for i, v in enumerate(channel_summary['profit_margin']):
        axes[2].text(i, v, f'{v:.1f}%', ha='center', va='bottom')
        
    plt.tight_layout()
    plt.savefig('plots/4_2_channel_metrics.png')
    plt.close()
    
    top_channel = channel_summary.sort_values('revenue', ascending=False).iloc[0]
    print(f"Key Insight: Top channel by revenue is {top_channel['channel']} ({format_inr(top_channel['revenue'])}).")

def section_5_regional_analysis(df):
    print('\n' + '='*60)
    print('SECTION 5: REGIONAL ANALYSIS')
    print('='*60)
    
    # 5.1 Revenue by region
    region_rev = df.groupby('region')['revenue'].sum().reset_index().sort_values('revenue', ascending=False)
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=region_rev, x='region', y='revenue', palette='viridis')
    plt.title('Revenue by Region', fontsize=16)
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    for i, v in enumerate(region_rev['revenue']):
        ax.text(i, v, inr_formatter(v, None), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('plots/5_1_revenue_by_region.png')
    plt.close()
    
    # 5.2 Top categories per region
    reg_cat = df.groupby(['region', 'category'])['revenue'].sum().reset_index()
    top_n_cats = 3
    # Get top 3 categories per region
    top_reg_cat = reg_cat.groupby('region').apply(lambda x: x.nlargest(top_n_cats, 'revenue')).reset_index(drop=True)
    
    plt.figure(figsize=(14, 8))
    ax = sns.barplot(data=top_reg_cat, x='region', y='revenue', hue='category', palette='Set2')
    plt.title(f'Top {top_n_cats} Categories by Region', fontsize=16)
    plt.xlabel('Region', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    plt.legend(title='Category', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('plots/5_2_top_categories_per_region.png')
    plt.close()
    
    top_region = region_rev.iloc[0]
    print(f"Key Insight: {top_region['region']} is the leading region with {format_inr(top_region['revenue'])} in revenue.")

def section_6_seasonality(df):
    print('\n' + '='*60)
    print('SECTION 6: SEASONALITY & TRENDS')
    print('='*60)
    
    # 6.1 Monthly sales volume heatmap
    monthly_sales = df.groupby(['year', 'month'])['revenue'].sum().unstack(level=0)
    plt.figure(figsize=(10, 8))
    sns.heatmap(monthly_sales, annot=True, fmt=".0f", cmap='YlOrRd', cbar_kws={'format': ticker.FuncFormatter(inr_formatter)})
    plt.title('Monthly Revenue Heatmap (Month vs Year)', fontsize=16)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Month', fontsize=12)
    plt.tight_layout()
    plt.savefig('plots/6_1_monthly_revenue_heatmap.png')
    plt.close()
    
    # 6.2 Day-of-week sales pattern
    dow_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    dow_rev = df.groupby('day_of_week')['revenue'].sum().reindex(dow_order).reset_index()
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=dow_rev, x='day_of_week', y='revenue', color='goldenrod')
    plt.title('Sales Pattern by Day of Week', fontsize=16)
    plt.xlabel('Day of Week', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    plt.tight_layout()
    plt.savefig('plots/6_2_day_of_week_sales.png')
    plt.close()
    
    # 6.3 Festival season impact
    df['is_festival'] = df['month'].isin([10, 11])
    fest_rev = df.groupby('is_festival').agg(
        avg_monthly_rev=('revenue', lambda x: x.sum() / (2 if x.name else 10))
    ).reset_index()
    fest_rev['is_festival'] = fest_rev['is_festival'].map({True: 'Festival (Oct-Nov)', False: 'Rest of Year'})
    
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=fest_rev, x='is_festival', y='avg_monthly_rev', palette='Set1')
    plt.title('Average Monthly Revenue: Festival vs Rest of Year', fontsize=16)
    plt.xlabel('Season', fontsize=12)
    plt.ylabel('Avg Monthly Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    for i, v in enumerate(fest_rev['avg_monthly_rev']):
        ax.text(i, v, inr_formatter(v, None), ha='center', va='bottom')
    plt.tight_layout()
    plt.savefig('plots/6_3_festival_impact.png')
    plt.close()
    
    print("Key Insight: Heatmaps and Festival vs Non-Festival comparisons highlight seasonal sales peaks.")

def section_7_discount_impact(df):
    print('\n' + '='*60)
    print('SECTION 7: DISCOUNT IMPACT ANALYSIS')
    print('='*60)
    
    # 7.1 Scatter plot
    plt.figure(figsize=(12, 6))
    sns.scatterplot(data=df.sample(min(10000, len(df))), x='discount_pct', y='revenue', alpha=0.5)
    plt.title('Discount % vs Revenue (Sampled)', fontsize=16)
    plt.xlabel('Discount (%)', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    plt.tight_layout()
    plt.savefig('plots/7_1_discount_vs_revenue.png')
    plt.close()
    
    # 7.2 Discount distribution
    plt.figure(figsize=(12, 6))
    sns.histplot(df['discount_pct'].dropna(), bins=20, kde=True, color='purple')
    plt.title('Discount Percentage Distribution', fontsize=16)
    plt.xlabel('Discount (%)', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.tight_layout()
    plt.savefig('plots/7_2_discount_distribution.png')
    plt.close()
    
    # 7.3 Avg discount by season
    if 'season' in df.columns:
        plt.figure(figsize=(12, 6))
        season_disc = df.groupby('season')['discount_pct'].mean().reset_index()
        ax = sns.barplot(data=season_disc, x='season', y='discount_pct', color='teal')
        plt.title('Average Discount by Season', fontsize=16)
        plt.xlabel('Season', fontsize=12)
        plt.ylabel('Avg Discount (%)', fontsize=12)
        for i, v in enumerate(season_disc['discount_pct']):
            ax.text(i, v, f'{v:.1f}%', ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig('plots/7_3_discount_by_season.png')
        plt.close()
        
    # 7.4 Correlation discount vs return_flag
    corr = df[['discount_pct', 'return_flag']].corr().iloc[0, 1]
    print(f"Correlation between discount percentage and return flag: {corr:.3f}")

def section_8_pareto_analysis(df):
    print('\n' + '='*60)
    print('SECTION 8: PARETO ANALYSIS (80/20 RULE)')
    print('='*60)
    
    prod_rev = df.groupby('product_name')['revenue'].sum().sort_values(ascending=False).reset_index()
    prod_rev['cumulative_revenue'] = prod_rev['revenue'].cumsum()
    prod_rev['cum_rev_pct'] = 100 * prod_rev['cumulative_revenue'] / prod_rev['revenue'].sum()
    prod_rev['cum_prod_pct'] = 100 * (prod_rev.index + 1) / len(prod_rev)
    
    plt.figure(figsize=(12, 6))
    sns.lineplot(data=prod_rev, x='cum_prod_pct', y='cum_rev_pct', color='darkred')
    plt.axhline(80, color='gray', linestyle='--')
    plt.axvline(20, color='gray', linestyle='--')
    plt.title('Pareto Analysis: Cumulative Revenue by Products', fontsize=16)
    plt.xlabel('% of Products', fontsize=12)
    plt.ylabel('% of Cumulative Revenue', fontsize=12)
    plt.tight_layout()
    plt.savefig('plots/8_1_pareto_analysis.png')
    plt.close()
    
    top_20_rev_pct = prod_rev[prod_rev['cum_prod_pct'] <= 20]['cum_rev_pct'].max()
    print(f"Key Insight: Top 20% of products contribute to {top_20_rev_pct:.1f}% of total revenue.")

def section_9_customer_insights(df):
    print('\n' + '='*60)
    print('SECTION 9: CUSTOMER INSIGHTS')
    print('='*60)
    
    # 9.1 Orders per customer
    orders_per_cust = df.groupby('customer_id')['order_id'].nunique()
    plt.figure(figsize=(12, 6))
    sns.histplot(orders_per_cust, bins=range(1, max(orders_per_cust)+2), discrete=True, color='indigo')
    plt.title('Distribution of Orders per Customer', fontsize=16)
    plt.xlabel('Number of Orders', fontsize=12)
    plt.ylabel('Number of Customers', fontsize=12)
    plt.tight_layout()
    plt.savefig('plots/9_1_orders_per_customer.png')
    plt.close()
    
    # 9.2 Revenue by customer segment
    if 'customer_segment' in df.columns:
        plt.figure(figsize=(12, 6))
        seg_rev = df.groupby('customer_segment')['revenue'].sum().reset_index()
        ax = sns.barplot(data=seg_rev, x='customer_segment', y='revenue', palette='pastel')
        plt.title('Revenue by Customer Segment', fontsize=16)
        plt.xlabel('Customer Segment', fontsize=12)
        plt.ylabel('Revenue (INR)', fontsize=12)
        ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
        for i, v in enumerate(seg_rev['revenue']):
            ax.text(i, v, inr_formatter(v, None), ha='center', va='bottom')
        plt.tight_layout()
        plt.savefig('plots/9_2_revenue_by_segment.png')
        plt.close()
        
    # 9.3 Top 10 customers
    top_10_cust = df.groupby('customer_id')['revenue'].sum().nlargest(10).reset_index()
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(data=top_10_cust, x='customer_id', y='revenue', order=top_10_cust['customer_id'], palette='coolwarm')
    plt.title('Top 10 Customers by Revenue', fontsize=16)
    plt.xlabel('Customer ID', fontsize=12)
    plt.ylabel('Revenue (INR)', fontsize=12)
    ax.yaxis.set_major_formatter(ticker.FuncFormatter(inr_formatter))
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('plots/9_3_top_10_customers.png')
    plt.close()
    
    print(f"Key Insight: Top customer ({top_10_cust.iloc[0]['customer_id']}) generated {format_inr(top_10_cust.iloc[0]['revenue'])}.")

def main():
    print("Starting Comprehensive EDA...")
    setup_environment()
    
    filepath = '../data/fashion_retail_sales.csv'
    df = load_data(filepath)
    
    if df is not None:
        section_1_data_quality(df)
        section_2_revenue_analysis(df)
        section_3_category_performance(df)
        section_4_channel_deep_dive(df)
        section_5_regional_analysis(df)
        section_6_seasonality(df)
        section_7_discount_impact(df)
        section_8_pareto_analysis(df)
        section_9_customer_insights(df)
        print('\n' + '='*60)
        print('EDA Dashboard Generation Complete. All plots saved to plots/ directory.')
    else:
        print("EDA aborted due to data loading failure.")

if __name__ == '__main__':
    main()
