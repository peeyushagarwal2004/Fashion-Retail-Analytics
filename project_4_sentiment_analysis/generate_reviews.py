import pandas as pd
import numpy as np
import random
import os
import string

def generate_highly_chaotic_reviews():
    data_path = '../data/fashion_retail_sales.csv'
    if not os.path.exists(data_path):
        return

    df = pd.read_csv(data_path)
    products = df[['product_name', 'category']].drop_duplicates().reset_index(drop=True)
    
    reviews = []
    
    # Large overlapping bags of words
    good_words = ["love", "great", "perfect", "good", "nice", "beautiful", "amazing", "comfortable", "stunning"]
    bad_words = ["terrible", "awful", "bad", "cheap", "poor", "worst", "disappointed", "ugly", "uncomfortable"]
    neutral_words = ["okay", "average", "decent", "fine", "standard", "expected", "meh"]
    overlap_words = ["quality", "fabric", "fit", "color", "price", "shipping", "size", "material"]
    
    for _ in range(3000):
        prod_row = products.sample(1).iloc[0]
        prod = prod_row['product_name']
        
        rand = random.random()
        
        if rand < 0.5: 
            sentiment = "Positive"
            # To confuse the model, occasionally use "not [bad_word]"
            if random.random() < 0.2:
                text = f"Honestly, it is not {random.choice(bad_words)}. The {random.choice(overlap_words)} is quite {random.choice(good_words)}."
            else:
                text = f"I {random.choice(good_words)} this {prod}! {random.choice(overlap_words).capitalize()} is {random.choice(good_words)}."
                
            # Add a confusing contrasting clause
            if random.random() < 0.3:
                text += f" Even though the {random.choice(overlap_words)} was a bit {random.choice(bad_words)}, I still {random.choice(good_words)} it."
            
        elif rand < 0.75: 
            sentiment = "Neutral"
            text = f"The {prod} is {random.choice(neutral_words)}. Not {random.choice(good_words)}, but not {random.choice(bad_words)} either."
            if random.random() < 0.5:
                text += f" The {random.choice(overlap_words)} is just {random.choice(neutral_words)}."
            
        else: 
            sentiment = "Negative"
            if random.random() < 0.2:
                # Confusing structure for negative
                text = f"I really wanted to {random.choice(good_words)} it, but it is {random.choice(bad_words)}."
            else:
                text = f"Very {random.choice(bad_words)} {prod}. The {random.choice(overlap_words)} is {random.choice(bad_words)}."
                
            if random.random() < 0.3:
                text += f" Not {random.choice(good_words)} at all."

        # Add heavy noise (drop random characters, remove punctuation, add typos)
        if random.random() < 0.3:
            text = text.lower().translate(str.maketrans('', '', string.punctuation))
        if random.random() < 0.1:
            # random swap of adjacent characters (typo simulation)
            if len(text) > 5:
                idx = random.randint(1, len(text)-3)
                text = text[:idx] + text[idx+1] + text[idx] + text[idx+2:]
                
        reviews.append({
            'review_id': f"REV-{random.randint(10000, 99999)}",
            'product_name': prod,
            'category': prod_row['category'],
            'rating': 5 if sentiment=="Positive" else (3 if sentiment=="Neutral" else 1),
            'review_text': text,
            'actual_sentiment_label': sentiment
        })
        
    pd.DataFrame(reviews).to_csv('../data/fashion_reviews.csv', index=False)

if __name__ == '__main__':
    generate_highly_chaotic_reviews()
