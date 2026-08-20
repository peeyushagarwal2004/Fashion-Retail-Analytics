# Project 4: Sentiment Analysis on Fashion Reviews (Supervised ML)

## 📋 Objective

Simulate ElixirIQ's **Customer Sentiment Intelligence** by extracting emotional tone from unstructured product reviews using a **Supervised Machine Learning Model** (TF-IDF + Logistic Regression) with automated Hyperparameter Tuning.

## 💾 The Dataset (Real Amazon Shoe Reviews)
To prove the pipeline on real, noisy human data, we use the `datasets` library to pull 5,000 authentic **Amazon Shoe Reviews** directly from Hugging Face (`juliensimon/amazon-shoe-reviews`). 
*   **Negative:** 1-2 Star Reviews
*   **Neutral:** 3 Star Reviews
*   **Positive:** 4-5 Star Reviews

## 🧰 Tools & Techniques

| Tool/Technique | Purpose |
|---|---|
| `datasets` (Hugging Face) | Fetching authentic, open-source e-commerce review data |
| `scikit-learn` (`TfidfVectorizer`) | Converting unstructured text into numerical feature matrices |
| `scikit-learn` (`LogisticRegression`) | Supervised Machine Learning classification |
| `scikit-learn` (`GridSearchCV`) | Automated hyperparameter tuning (Cross-Validation) |

## 🏗️ Methodology

### 1. Feature Engineering (TF-IDF)
We converted the raw `review_text` strings into a mathematical matrix using **Term Frequency-Inverse Document Frequency (TF-IDF)**.

### 2. Supervised Machine Learning & Tuning
We trained a `LogisticRegression` classifier on 80% of the data. To maximize efficiency, we ran a Grid Search with 5-fold cross-validation. 
**Best Hyperparameters Discovered:**
*   `clf__C`: 1.0 (Balanced regularization)
*   `tfidf__max_features`: None (The model chose to use the entire vocabulary to decipher the messy human text).
*   `tfidf__ngram_range`: (1, 2) (Unigrams and Bigrams).

### 3. Model Evaluation
On the unseen 20% test set, the model achieved **68.6% Accuracy**. 
While 100% is possible on synthetic data, 68.6% is a highly realistic baseline for a 3-class problem on messy, short-form e-commerce text using classical ML (without deep learning/BERT). The model excelled at identifying Positive and Negative reviews, but struggled with "Neutral" (3-star) reviews, which frequently contain strongly polarized text.

## ▶️ How to Run

```bash
# 1. Install requirements
pip install textblob wordcloud scikit-learn datasets pandas

# 2. Fetch the real review dataset from Hugging Face
python fetch_real_data.py

# 3. Run the ML sentiment analysis & tuning script
python sentiment_analysis.py
```
