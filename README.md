# 👗 Fashion Retail Analytics Portfolio

Welcome to the **Fashion Retail Analytics** repository! This project simulates the workflow of a Data Analyst/Data Scientist working at a modern fashion retail brand. It contains four end-to-end data projects designed to showcase a wide range of analytical and machine learning skills.

---

## 📂 Project Structure

This repository is divided into four distinct projects, each focusing on a different aspect of retail analytics:

### [Project 1: Sales EDA & Interactive Dashboard](./project_1_eda_dashboard)
*   **Goal:** Clean, analyze, and visualize a 10,000-row fashion retail sales dataset.
*   **Skills:** Exploratory Data Analysis (EDA), Data Cleaning, Pandas, Matplotlib, Plotly.
*   **Deliverable:** An interactive Streamlit dashboard (`app.py`) allowing stakeholders to filter revenue, return rates, and category performance by date and channel.

### [Project 2: Inventory Demand Forecasting](./project_2_demand_forecasting)
*   **Goal:** Predict future demand to optimize inventory levels and prevent stockouts.
*   **Skills:** Time-Series Analysis, Holt-Winters Exponential Smoothing, Supply Chain Analytics.
*   **Deliverable:** A Python script calculating Safety Stock, Reorder Points (ROP), Economic Order Quantity (EOQ), and generating forecast visualizations.

### [Project 3: Customer Segmentation (Unsupervised ML)](./project_3_customer_segmentation)
*   **Goal:** Group customers based on purchasing behavior for targeted marketing.
*   **Skills:** RFM (Recency, Frequency, Monetary) Analysis, K-Means Clustering, Data Scaling (`StandardScaler`).
*   **Deliverable:** Algorithmically segments customers into 4 distinct groups (e.g., Champions, At-Risk) and generates distribution charts.

### [Project 4: Sentiment Analysis on Fashion Reviews (Ensemble ML)](./project_4_sentiment_analysis)
*   **Goal:** Extract emotional sentiment from raw, unstructured Amazon Shoe Reviews.
*   **Skills:** Natural Language Processing (NLTK), TF-IDF, Ensemble Machine Learning (XGBoost, Bagging, Logistic Regression), Hyperparameter Tuning (`RandomizedSearchCV`).
*   **Deliverable:** A highly optimized `VotingClassifier` pipeline that achieves **87.7% accuracy** on 23,000+ real-world reviews, complete with clean Word Clouds.

---

## 🛠️ Technology Stack
*   **Language:** Python 3.x
*   **Data Manipulation:** `pandas`, `numpy`
*   **Machine Learning:** `scikit-learn`, `xgboost`
*   **NLP:** `nltk`, Hugging Face `datasets`
*   **Visualization:** `matplotlib`, `seaborn`, `plotly`, `wordcloud`
*   **Dashboarding:** `streamlit`

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/peeyushagarwal2004/Fashion-Retail-Analytics.git
   cd Fashion-Retail-Analytics
   ```
2. Install the required dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn plotly streamlit scikit-learn xgboost nltk wordcloud datasets
   ```
3. Navigate into any project folder and run the respective scripts. For example, to launch the dashboard:
   ```bash
   cd project_1_eda_dashboard
   streamlit run app.py
   ```

---
*Created by [Peeyush Agarwal](https://github.com/peeyushagarwal2004).*
