import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from utils import load_data, format_inr, format_lakhs, calculate_kpis, filter_data

# Page Config
st.set_page_config(page_title='ElixirIQ Fashion Analytics', page_icon='👗', layout='wide')

# Custom CSS for styling
st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 0.5rem;
        box-shadow: 0 1px 3px rgba(0,0,0,0.12);
    }
</style>
""", unsafe_allow_html=True)

# Custom color sequence: deep purples, golds, teals
FASHION_COLORS = ['#4a148c', '#d4af37', '#00695c', '#880e4f', '#ff8f00', '#0277bd', '#c2185b', '#00838f']

def apply_chart_style(fig):
    """Applies clean styling to Plotly charts."""
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        margin=dict(l=20, r=20, t=40, b=20)
    )
    return fig

# Load data
df = load_data()

# Sidebar
st.sidebar.markdown("<h2 style='text-align: center;'>👗 ElixirIQ Analytics</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

if df.empty:
    st.error("No data loaded. Please ensure '../data/fashion_retail_sales.csv' exists.")
    st.stop()

# Filters
min_date = df['order_date'].min().date()
max_date = df['order_date'].max().date()

st.sidebar.subheader("Filters")
date_range = st.sidebar.date_input("Date Range", [min_date, max_date], min_value=min_date, max_value=max_date)

channels = st.sidebar.multiselect("Channel", options=sorted(df['channel'].dropna().unique()))
categories = st.sidebar.multiselect("Category", options=sorted(df['category'].dropna().unique()))
regions = st.sidebar.multiselect("Region", options=sorted(df['region'].dropna().unique()))

if st.sidebar.button("Reset Filters"):
    st.rerun()

# Apply Filters
filtered_df = filter_data(df, date_range, channels, categories, regions)

if filtered_df.empty:
    st.warning('No data matches your filters. Please adjust your selections.')
    st.stop()

# KPIs Calculation
kpis = calculate_kpis(filtered_df)

# Row 1: KPI Cards
col1, col2, col3, col4, col5, col6 = st.columns(6)
with col1:
    st.metric("Total Revenue", format_lakhs(kpis['total_revenue']))
with col2:
    st.metric("Total Orders", f"{kpis['total_orders']:,}")
with col3:
    st.metric("Avg Order Value", format_inr(int(kpis['avg_order_value'])))
with col4:
    st.metric("Profit Margin", f"{kpis['profit_margin']:.1f}%")
with col5:
    st.metric("Return Rate", f"{kpis['return_rate']:.1f}%")
with col6:
    st.metric("Unique Customers", f"{kpis['total_customers']:,}")

st.markdown("---")

# Row 2
r2c1, r2c2 = st.columns(2)

with r2c1:
    st.subheader("Monthly Revenue Trend")
    monthly_rev = filtered_df.groupby(pd.Grouper(key='order_date', freq='ME'))['revenue'].sum().reset_index()
    fig1 = px.line(monthly_rev, x='order_date', y='revenue', color_discrete_sequence=FASHION_COLORS, markers=True)
    apply_chart_style(fig1)
    st.plotly_chart(fig1, use_container_width=True)

with r2c2:
    st.subheader("Revenue by Category")
    cat_rev = filtered_df.groupby('category')['revenue'].sum().sort_values().reset_index()
    fig2 = px.bar(cat_rev, x='revenue', y='category', orientation='h', color_discrete_sequence=FASHION_COLORS)
    apply_chart_style(fig2)
    st.plotly_chart(fig2, use_container_width=True)

# Row 3
r3c1, r3c2 = st.columns(2)
with r3c1:
    st.subheader("Channel Revenue Split")
    channel_rev = filtered_df.groupby('channel')['revenue'].sum().reset_index()
    fig3 = px.pie(channel_rev, values='revenue', names='channel', hole=0.4, color_discrete_sequence=FASHION_COLORS)
    apply_chart_style(fig3)
    st.plotly_chart(fig3, use_container_width=True)

with r3c2:
    st.subheader("Regional Revenue Distribution")
    reg_rev = filtered_df.groupby('region')['revenue'].sum().reset_index()
    fig4 = px.bar(reg_rev, x='region', y='revenue', color_discrete_sequence=FASHION_COLORS)
    apply_chart_style(fig4)
    st.plotly_chart(fig4, use_container_width=True)

# Row 4
r4c1, r4c2 = st.columns(2)
with r4c1:
    st.subheader("Monthly Sales Heatmap")
    df_heat = filtered_df.copy()
    df_heat['year'] = df_heat['order_date'].dt.year
    df_heat['month'] = df_heat['order_date'].dt.month_name()
    heatmap_data = df_heat.groupby(['year', 'month'])['revenue'].sum().reset_index()
    heatmap_pivot = heatmap_data.pivot(index='year', columns='month', values='revenue').fillna(0)
    
    month_order = ['January', 'February', 'March', 'April', 'May', 'June', 'July', 'August', 'September', 'October', 'November', 'December']
    heatmap_pivot = heatmap_pivot.reindex(columns=[m for m in month_order if m in heatmap_pivot.columns])
    
    fig5 = px.imshow(heatmap_pivot, color_continuous_scale='Purples', aspect="auto")
    apply_chart_style(fig5)
    st.plotly_chart(fig5, use_container_width=True)

with r4c2:
    st.subheader("Discount vs Revenue")
    fig6 = px.scatter(filtered_df, x='discount_pct', y='revenue', color='category', opacity=0.7, color_discrete_sequence=FASHION_COLORS)
    apply_chart_style(fig6)
    st.plotly_chart(fig6, use_container_width=True)

# Row 5
st.subheader("Top 10 Products by Revenue")
top_products = filtered_df.groupby('product_name')['revenue'].sum().sort_values(ascending=False).head(10).reset_index()
fig7 = px.bar(top_products, x='revenue', y='product_name', orientation='h', color_discrete_sequence=[FASHION_COLORS[0]])
fig7.update_layout(yaxis={'categoryorder':'total ascending'})
apply_chart_style(fig7)
st.plotly_chart(fig7, use_container_width=True)

# Row 6
with st.expander("View Raw Data"):
    st.dataframe(filtered_df, use_container_width=True)
    csv = filtered_df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Data as CSV",
        data=csv,
        file_name='filtered_fashion_data.csv',
        mime='text/csv',
    )
