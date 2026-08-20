import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

def generate_fashion_data(num_rows=10000, seed=42):
    """
    Generates a realistic synthetic fashion retail dataset.
    """
    np.random.seed(seed)
    
    # 1. Order IDs
    order_ids = [f'ORD-{i}' for i in range(10001, 10001 + num_rows)]
    
    # 2. Dates with seasonality
    start_date = datetime(2023, 1, 1)
    end_date = datetime(2025, 6, 30)
    total_days = (end_date - start_date).days
    
    # Base probabilities for days of the year (1-365)
    # Higher in Oct-Nov (300-330) and Jun-Jul (150-210), lower in Jan-Feb (1-60)
    day_probs = np.ones(366)
    day_probs[274:334] *= 2.5  # Oct-Nov
    day_probs[152:212] *= 1.8  # Jun-Jul
    day_probs[0:60] *= 0.5     # Jan-Feb
    day_probs = day_probs / day_probs.sum()
    
    # Generate random dates based on seasonality
    # To keep it simple, generate random days from start_date
    # Since total_days > 365, we generate random dates and apply month-based probabilities
    
    random_days_offset = np.random.randint(0, total_days, num_rows)
    dates = [start_date + timedelta(days=int(d)) for d in random_days_offset]
    
    # Adjust for seasonality by resampling dates that fall in low density months
    # A simpler approach: generate months with weighted probabilities, then random days within them
    months_weights = {
        1: 0.5, 2: 0.5, 3: 1.0, 4: 1.0, 5: 1.0, 6: 1.8, 
        7: 1.8, 8: 1.0, 9: 1.0, 10: 2.5, 11: 2.5, 12: 1.5
    }
    
    # Create a list of all valid dates between start and end
    all_dates = [start_date + timedelta(days=x) for x in range(total_days + 1)]
    date_probs = np.array([months_weights[d.month] for d in all_dates])
    date_probs = date_probs / date_probs.sum()
    
    selected_dates = np.random.choice(all_dates, size=num_rows, p=date_probs)
    # Sort dates for chronological order
    selected_dates.sort()
    
    # 3. Customer IDs
    customer_ids_pool = [f'CUST-{i:04d}' for i in range(1, 2001)]
    customer_ids = np.random.choice(customer_ids_pool, size=num_rows)
    
    # 4. Customer Segments
    segments_pool = ['New', 'Returning', 'VIP']
    segments_probs = [0.3, 0.5, 0.2]
    # In a real scenario, segments might be tied to customer_id, 
    # but for simplicity, we map customer_id to a fixed segment
    cust_segment_map = {c: np.random.choice(segments_pool, p=segments_probs) for c in customer_ids_pool}
    customer_segments = [cust_segment_map[c] for c in customer_ids]
    
    # 5. Product Categories & Sub-Categories
    product_hierarchy = {
        'Tops': {
            'Casual Tops': ['Cotton T-Shirt', 'Linen Top', 'Basic Tee', 'Crop Top'],
            'Formal Shirts': ['Oxford Shirt', 'Silk Button-down', 'Striped Blouse'],
            'Blouses': ['Silk Blouse', 'Chiffon Blouse', 'Floral Peplum']
        },
        'Dresses': {
            'Maxi': ['Floral Maxi Dress', 'Tiered Maxi', 'Boho Maxi'],
            'Midi': ['Wrap Midi Dress', 'Pleated Midi', 'Ribbed Midi'],
            'Mini': ['Sequin Mini', 'Denim Mini Dress', 'Skater Dress']
        },
        'Bottoms': {
            'Jeans': ['Skinny Jeans', 'Straight Leg Denim', 'Wide Leg Jeans'],
            'Trousers': ['Linen Trousers', 'Tailored Pants', 'Chinos'],
            'Skirts': ['Pleated Skirt', 'Denim Skirt', 'Pencil Skirt']
        },
        'Footwear': {
            'Sneakers': ['Leather Sneakers', 'Canvas Sneakers', 'Chunky Sneakers'],
            'Heels': ['Stiletto Pumps', 'Block Heels', 'Strappy Sandals'],
            'Flats': ['Ballet Flats', 'Loafers', 'Mules']
        },
        'Accessories': {
            'Jewelry': ['Pearl Necklace', 'Gold Hoop Earrings', 'Silver Bracelet'],
            'Bags': ['Leather Tote', 'Crossbody Bag', 'Canvas Shopper'],
            'Belts': ['Leather Belt', 'Chain Belt', 'Suede Belt']
        },
        'Outerwear': {
            'Jackets': ['Denim Jacket', 'Leather Biker Jacket', 'Bomber Jacket'],
            'Coats': ['Trench Coat', 'Wool Blend Coat', 'Puffer Coat']
        },
        'Ethnic Wear': {
            'Kurtas': ['Cotton Kurta', 'Silk Kurta', 'Embroidered Kurta'],
            'Sarees': ['Silk Saree', 'Georgette Saree', 'Chiffon Saree'],
            'Lehengas': ['Bridal Lehenga', 'Party Wear Lehenga', 'Printed Lehenga']
        }
    }
    
    # Flatten products for easy sampling
    products = []
    for cat, subcats in product_hierarchy.items():
        for subcat, items in subcats.items():
            for item in items:
                products.append({'category': cat, 'sub_category': subcat, 'product_name': item})
    
    # Base price mapping by category
    base_price_range = {
        'Accessories': (499, 2999),
        'Tops': (799, 3499),
        'Bottoms': (999, 4999),
        'Dresses': (1499, 6999),
        'Footwear': (1299, 7999),
        'Outerwear': (2499, 11999),
        'Ethnic Wear': (1999, 15999)
    }
    
    product_choices = np.random.choice(len(products), size=num_rows)
    chosen_products = [products[i] for i in product_choices]
    
    categories = [p['category'] for p in chosen_products]
    sub_categories = [p['sub_category'] for p in chosen_products]
    product_names = [p['product_name'] for p in chosen_products]
    
    # 6. Brands
    brands = ['Luxe Line', 'Urban Edge', 'Classic Core', 'Desi Vogue', 'Street Style']
    brand_col = np.random.choice(brands, size=num_rows)
    
    # 7. Channels
    channels = ['DTC Website', 'Wholesale', 'Showroom']
    channel_probs = [0.45, 0.35, 0.20]
    channel_col = np.random.choice(channels, p=channel_probs, size=num_rows)
    
    # 8. Regions
    regions = ['North', 'South', 'West', 'East']
    region_probs = [0.30, 0.25, 0.30, 0.15]
    region_col = np.random.choice(regions, p=region_probs, size=num_rows)
    
    # 9. Quantities
    quantities = []
    for ch in channel_col:
        if ch == 'Wholesale':
            quantities.append(np.random.randint(5, 51))
        else:
            quantities.append(np.random.randint(1, 4))
    
    # 10. Unit Prices & Base Prices
    unit_prices = []
    for i in range(num_rows):
        cat = categories[i]
        min_p, max_p = base_price_range[cat]
        base_p = np.random.randint(min_p, max_p)
        
        ch = channel_col[i]
        if ch == 'Wholesale':
            base_p = int(base_p * np.random.uniform(0.75, 0.85)) # 15-25% lower
        elif ch == 'Showroom':
            base_p = int(base_p * np.random.uniform(1.05, 1.15)) # slightly higher
        
        # VIP customers buy more expensive items (shift price up slightly)
        if customer_segments[i] == 'VIP':
            base_p = min(int(base_p * 1.2), max_p)
            
        unit_prices.append(base_p)
    
    # 11. Discounts
    discount_pct = []
    for i in range(num_rows):
        dt = selected_dates[i]
        ch = channel_col[i]
        
        # Base discount
        disc = np.random.uniform(0, 0.15)
        
        # Sale seasons
        if dt.month in [1, 6, 7]:
            disc = np.random.uniform(0.15, 0.40)
            
        # Wholesale discount addition
        if ch == 'Wholesale':
            disc = min(disc + 0.10, 0.40)
            
        # Random no-discount chance
        if np.random.random() < 0.4 and ch != 'Wholesale':
            disc = 0.0
            
        discount_pct.append(round(disc, 2))
        
    # 12. Revenue, Cost, Profit
    revenue = []
    cost_price = []
    profit = []
    
    for i in range(num_rows):
        rev = quantities[i] * unit_prices[i] * (1 - discount_pct[i])
        revenue.append(round(rev, 2))
        
        cp = unit_prices[i] * np.random.uniform(0.40, 0.60)
        cost_price.append(round(cp, 2))
        
        prof = rev - (cp * quantities[i])
        profit.append(round(prof, 2))
        
    # 13. Return Flag
    return_flag = []
    for i in range(num_rows):
        cat = categories[i]
        if cat == 'Footwear':
            prob = 0.15
        elif cat == 'Dresses':
            prob = 0.12
        else:
            prob = 0.08
            
        return_flag.append(np.random.choice([0, 1], p=[1-prob, prob]))
        
    # 14. Payment Method
    payment_methods = ['UPI', 'Credit Card', 'Debit Card', 'COD', 'Net Banking']
    payment_probs = [0.40, 0.25, 0.15, 0.15, 0.05]
    payment_col = np.random.choice(payment_methods, p=payment_probs, size=num_rows)
    
    # 15. Seasons
    seasons = []
    for dt in selected_dates:
        year = dt.year
        if dt.month >= 2 and dt.month <= 7:
            seasons.append(f'Spring/Summer {year}')
        else:
            # Fall/Winter spans across year change
            if dt.month == 1:
                seasons.append(f'Fall/Winter {year-1}')
            else:
                seasons.append(f'Fall/Winter {year}')
                
    # Create DataFrame
    df = pd.DataFrame({
        'order_id': order_ids,
        'order_date': [dt.strftime('%Y-%m-%d') for dt in selected_dates],
        'customer_id': customer_ids,
        'customer_segment': customer_segments,
        'product_name': product_names,
        'category': categories,
        'sub_category': sub_categories,
        'brand': brand_col,
        'channel': channel_col,
        'region': region_col,
        'quantity': quantities,
        'unit_price': unit_prices,
        'discount_pct': discount_pct,
        'revenue': revenue,
        'cost_price': cost_price,
        'profit': profit,
        'return_flag': return_flag,
        'payment_method': payment_col,
        'season': seasons
    })
    
    return df

if __name__ == "__main__":
    print("Generating fashion retail dataset...")
    df = generate_fashion_data(10000, seed=42)
    
    output_dir = r"p:\NWN Summer\NwN_Work\ElixirIQ-Fashion-Analytics\data"
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, "fashion_retail_sales.csv")
    
    df.to_csv(output_path, index=False)
    
    print(f"\nDataset saved successfully to: {output_path}")
    print("-" * 40)
    print("SUMMARY STATISTICS")
    print("-" * 40)
    print(f"Row count: {df.shape[0]:,}")
    print(f"Column count: {df.shape[1]}")
    print(f"Date range: {df['order_date'].min()} to {df['order_date'].max()}")
    print(f"Total Revenue: ₹{df['revenue'].sum():,.2f}")
    print(f"Total Profit: ₹{df['profit'].sum():,.2f}")
    print(f"Unique Customers: {df['customer_id'].nunique()}")
    print("-" * 40)
