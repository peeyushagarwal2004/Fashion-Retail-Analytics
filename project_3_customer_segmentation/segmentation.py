import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
import sys
import io
import warnings
warnings.filterwarnings('ignore')

# Fix Windows console encoding for ₹ symbol
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def setup_environment():
    """Create necessary directories and set plot styling."""
    os.makedirs('plots', exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("muted")

def calculate_rfm(df):
    """
    Calculates Recency, Frequency, and Monetary value for each customer.
    """
    print('\n' + '='*60)
    print('SECTION 1: RFM CALCULATION')
    print('='*60)
    
    # Simulate 'today' as 1 day after the latest purchase in the dataset
    latest_date = df['order_date'].max() + pd.Timedelta(days=1)
    
    # Calculate RFM metrics
    rfm = df.groupby('customer_id').agg({
        'order_date': lambda x: (latest_date - x.max()).days,
        'order_id': 'nunique',
        'revenue': 'sum'
    }).reset_index()
    
    rfm.rename(columns={
        'order_date': 'Recency',
        'order_id': 'Frequency',
        'revenue': 'Monetary'
    }, inplace=True)
    
    print(f"Calculated RFM for {len(rfm)} unique customers.")
    print("\nRFM Summary Statistics:")
    print(rfm[['Recency', 'Frequency', 'Monetary']].describe().round(2))
    
    return rfm

def apply_kmeans_clustering(rfm):
    """
    Applies K-Means clustering to the RFM metrics.
    """
    print('\n' + '='*60)
    print('SECTION 2: K-MEANS CLUSTERING')
    print('='*60)
    
    # 1. Scale the data (Standardization is crucial for K-Means)
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm[['Recency', 'Frequency', 'Monetary']])
    
    # 2. Fit K-Means (Assuming K=4 based on standard RFM profiling)
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)
    
    # 3. Dynamic Cluster Naming based on relative RFM scores
    cluster_means = rfm.groupby('Cluster')[['Recency', 'Frequency', 'Monetary']].mean()
    
    # Rank the clusters. Lower recency is better (rank ascending), higher F/M is better (rank descending)
    # Convert all to a standard scale where higher is better for easier summation
    rfm_ranks = cluster_means.rank(method='first')
    # Invert recency rank (so lowest recency gets highest rank score)
    rfm_ranks['Recency'] = 5 - rfm_ranks['Recency']
    
    rfm_ranks['Total_Score'] = rfm_ranks['Recency'] + rfm_ranks['Frequency'] + rfm_ranks['Monetary']
    rfm_ranks = rfm_ranks.sort_values('Total_Score', ascending=False)
    
    # Assign names based on rank (1st = Champions, 2nd = Loyal, 3rd = At Risk, 4th = Hibernating)
    segment_names = ["Champions", "Loyal Customers", "At-Risk", "Hibernating"]
    cluster_mapping = {cluster_id: name for cluster_id, name in zip(rfm_ranks.index, segment_names)}
    
    rfm['Segment'] = rfm['Cluster'].map(cluster_mapping)
    
    # 4. Profile the segments
    segment_profile = rfm.groupby('Segment').agg({
        'Recency': 'mean',
        'Frequency': 'mean',
        'Monetary': ['mean', 'count']
    }).round(1)
    
    # Flatten multi-index columns for cleaner printing
    segment_profile.columns = ['Avg_Recency', 'Avg_Frequency', 'Avg_Monetary', 'Customer_Count']
    segment_profile = segment_profile.sort_values('Avg_Monetary', ascending=False)
    
    print("\nCustomer Segment Profiles:")
    print(segment_profile.to_string())
    
    return rfm, segment_profile

def generate_visualizations(rfm, segment_profile):
    """
    Generates and saves business-ready plots.
    """
    print('\n' + '='*60)
    print('SECTION 3: VISUALIZATIONS')
    print('='*60)
    
    # Plot 1: Segment Distribution (Count)
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=segment_profile.index, y=segment_profile['Customer_Count'], palette='viridis')
    plt.title('Number of Customers per Segment', fontsize=14)
    plt.ylabel('Customer Count')
    plt.xlabel('Segment')
    
    # Add value labels
    for i, v in enumerate(segment_profile['Customer_Count']):
        ax.text(i, v + (v*0.02), str(v), ha='center', fontweight='bold')
        
    plt.tight_layout()
    plt.savefig('plots/1_segment_distribution.png', dpi=300)
    plt.close()
    
    # Plot 2: Scatter Plot (Recency vs Monetary)
    plt.figure(figsize=(12, 8))
    sns.scatterplot(data=rfm, x='Recency', y='Monetary', hue='Segment', 
                    palette='viridis', size='Frequency', sizes=(20, 400), alpha=0.7)
    plt.title('Customer Segments: Recency vs Monetary (Size = Frequency)', fontsize=14)
    plt.xlabel('Recency (Days since last purchase)')
    plt.ylabel('Monetary Value (Rs.)')
    
    # Format Y axis as INR
    current_values = plt.gca().get_yticks()
    plt.gca().set_yticklabels([f'Rs.{x:,.0f}' for x in current_values])
    
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('plots/2_recency_vs_monetary.png', dpi=300)
    plt.close()
    
    # Plot 3: 3D-like Boxplots for RFM distributions by segment
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    sns.boxplot(data=rfm, x='Segment', y='Recency', ax=axes[0], palette='viridis')
    axes[0].set_title('Recency by Segment')
    axes[0].tick_params(axis='x', rotation=45)
    
    sns.boxplot(data=rfm, x='Segment', y='Frequency', ax=axes[1], palette='viridis')
    axes[1].set_title('Frequency by Segment')
    axes[1].tick_params(axis='x', rotation=45)
    
    sns.boxplot(data=rfm, x='Segment', y='Monetary', ax=axes[2], palette='viridis')
    axes[2].set_title('Monetary by Segment')
    axes[2].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('plots/3_rfm_boxplots.png', dpi=300)
    plt.close()
    
    print("Plots saved to plots/ directory:")
    print("- 1_segment_distribution.png")
    print("- 2_recency_vs_monetary.png")
    print("- 3_rfm_boxplots.png")

def main():
    setup_environment()
    
    # Load dataset
    data_path = '../data/fashion_retail_sales.csv'
    if not os.path.exists(data_path):
        print(f"Error: Dataset not found at {data_path}. Please run generate_dataset.py first.")
        return
        
    print("Loading data...")
    df = pd.read_csv(data_path, parse_dates=['order_date'])
    
    # Process
    rfm = calculate_rfm(df)
    rfm, profile = apply_kmeans_clustering(rfm)
    generate_visualizations(rfm, profile)
    
    print('\n' + '='*60)
    print("Project 3 Analysis Complete.")

if __name__ == '__main__':
    main()
