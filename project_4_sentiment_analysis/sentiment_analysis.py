import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import os
import sys
import io
import re

import nltk
from nltk.stem import WordNetLemmatizer
from nltk.corpus import stopwords

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import BaggingClassifier, VotingClassifier
import xgboost as xgb
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

def setup_environment():
    os.makedirs('plots', exist_ok=True)
    plt.style.use('seaborn-v0_8-whitegrid')
    sns.set_palette("muted")

lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))
stop_words.update(['shoe', 'shoes', 'boot', 'boots', 'sneaker', 'sneakers', 'wear', 'worn', 'pair'])

def preprocess_text(text):
    text = str(text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    text = text.lower()
    tokens = text.split()
    tokens = [lemmatizer.lemmatize(word) for word in tokens if word not in stop_words]
    return ' '.join(tokens)

def train_and_evaluate_ensemble(df):
    print('\n' + '='*60)
    print('SECTION 1: ADVANCED NLP PREPROCESSING')
    print('='*60)
    
    df['review_text'] = df['review_text'].fillna('').astype(str)
    print(f"Applying Lemmatization and RegEx cleaning to {len(df)} reviews (this takes a moment)...")
    df['clean_text'] = df['review_text'].apply(preprocess_text)
    
    X = df['clean_text']
    y = df['actual_sentiment_label'] # 0 for Negative, 1 for Positive
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42, stratify=y)
    
    print('\n' + '='*60)
    print('SECTION 2: ENSEMBLE MACHINE LEARNING PIPELINE')
    print('='*60)
    print(f"Training on {len(X_train)} reviews. Testing on {len(X_test)} reviews.")
    
    # 1. Base Estimators
    print("\nBuilding Ensemble Models (XGBoost, Bagging, Logistic Regression)...")
    
    # Model A: LinearSVC wrapped in a BaggingClassifier for variance reduction
    svc = LinearSVC(C=0.1, class_weight='balanced', random_state=42)
    bagged_svc = BaggingClassifier(estimator=svc, n_estimators=10, random_state=42)
    
    # Model B: XGBoost Classifier (Gradient Boosting)
    xgb_model = xgb.XGBClassifier(
        n_estimators=150, 
        max_depth=8, 
        learning_rate=0.1, 
        random_state=42, 
        eval_metric='logloss'
    )
    
    # Model C: Logistic Regression
    lr_model = LogisticRegression(C=1.0, class_weight='balanced', max_iter=1000, random_state=42)
    
    # 2. The Voting Ensemble
    ensemble = VotingClassifier(estimators=[
        ('bagged_svc', bagged_svc),
        ('xgb', xgb_model),
        ('lr', lr_model)
    ], voting='hard')
    
    # 3. Master Pipeline with TF-IDF limits to keep XGBoost fast
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 3), 
            sublinear_tf=True, 
            min_df=5, 
            max_df=0.9, 
            max_features=10000
        )),
        ('clf', ensemble)
    ])
    
    print("Training the Master Ensemble Pipeline (This will take 30-90 seconds)...")
    pipeline.fit(X_train, y_train)
    
    # Evaluate
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    
    print(f"\n🚀 FINAL ENSEMBLE MODEL ACCURACY: {acc:.1%}")
    print("\nClassification Report:")
    # Map 0/1 back to Negative/Positive for the report
    target_names = ['Negative', 'Positive']
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    # Generate Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title(f'Ensemble NLP Sentiment Classification\nTest Accuracy: {acc:.1%}', fontsize=14)
    plt.ylabel('Actual Sentiment')
    plt.xlabel('Predicted Sentiment')
    plt.tight_layout()
    plt.savefig('plots/1_confusion_matrix.png', dpi=300)
    plt.close()
    
    df['predicted_sentiment'] = pipeline.predict(X)
    df['predicted_sentiment'] = df['predicted_sentiment'].map({0: 'Negative', 1: 'Positive'})
    return df

def generate_visualizations(df):
    print('\n' + '='*60)
    print('SECTION 3: VISUALIZATIONS & WORD CLOUDS')
    print('='*60)
    
    plt.figure(figsize=(10, 5))
    category_sentiment = pd.crosstab(df['category'], df['predicted_sentiment'], normalize='index') * 100
    category_sentiment = category_sentiment[['Positive', 'Negative']]
    category_sentiment.plot(kind='bar', stacked=True, color=['#2ca02c', '#d62728'], figsize=(10, 5))
    plt.title('Predicted Sentiment Breakdown by Category', fontsize=14)
    plt.ylabel('Percentage (%)')
    plt.xlabel('Category')
    plt.legend(title='Sentiment', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('plots/2_sentiment_by_category.png', dpi=300)
    plt.close()
    
    def create_wordcloud(text, filename, title, colormap):
        wc = WordCloud(width=800, height=400, background_color='white', colormap=colormap, max_words=100)
        wc.generate(text)
        
        plt.figure(figsize=(10, 5))
        plt.imshow(wc, interpolation='bilinear')
        plt.axis('off')
        plt.title(title, fontsize=16)
        plt.tight_layout()
        plt.savefig(f'plots/{filename}', dpi=300)
        plt.close()

    positive_text = " ".join(review for review in df[df['predicted_sentiment'] == 'Positive']['clean_text'])
    negative_text = " ".join(review for review in df[df['predicted_sentiment'] == 'Negative']['clean_text'])
    
    create_wordcloud(positive_text, '3_positive_wordcloud.png', 'Common Words in Positive Reviews', 'Greens')
    create_wordcloud(negative_text, '4_negative_wordcloud.png', 'Common Words in Negative Reviews', 'Reds')
    
    print("Plots saved to plots/ directory.")

def main():
    setup_environment()
    data_path = '../data/fashion_reviews.csv'
    if not os.path.exists(data_path):
        return
        
    print("Loading reviews data...")
    df = pd.read_csv(data_path)
    scored_df = train_and_evaluate_ensemble(df)
    generate_visualizations(scored_df)
    
    print('\n' + '='*60)
    print("Project 4 Analysis (Master Ensemble Edition) Complete.")

if __name__ == '__main__':
    main()
