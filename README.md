# ElixirIQ: End-to-End Fashion Retail Analytics

I built this repository to tackle the core data challenges faced by modern e-commerce and retail fashion brands. Instead of working on disconnected datasets, I wanted to build a cohesive, interconnected analytics engine for a single fashion brand ("ElixirIQ"). 

My goal was to see how much actionable business value I could extract from raw data by moving through the entire data science lifecycle—from basic reporting all the way to advanced machine learning.

I broke the work down into four sequential phases:

---

### [Phase 1: Understanding the Baseline (EDA & Dashboard)](./project_1_eda_dashboard)
Before applying any complex algorithms, I needed to understand what the business was actually doing. 
*   **What I did:** I cleaned and analyzed a 10,000-row transactional dataset and built a fully interactive **Streamlit dashboard**. 
*   **Business Impact:** This allows stakeholders to instantly filter through historical revenue, return rates, and category performance across different regions and sales channels (DTC, Wholesale, Showroom).

### [Phase 2: Supply Chain Optimization (Demand Forecasting)](./project_2_demand_forecasting)
Once I had a grasp on past sales, the next logical step was predicting *future* demand to prevent costly stockouts or overstock situations. 
*   **What I did:** I modeled the time-series data using **Holt-Winters Exponential Smoothing**.
*   **Business Impact:** I went beyond just predicting sales numbers and wrote logic to calculate actual supply chain metrics, including **Safety Stock**, **Reorder Points (ROP)**, and **Economic Order Quantity (EOQ)** for the brand's top categories.

### [Phase 3: Targeted Marketing (Customer Segmentation)](./project_3_customer_segmentation)
Knowing *what* we sell is important, but I needed to know *who* we were selling to.
*   **What I did:** I wrote an algorithm to calculate RFM (Recency, Frequency, Monetary) metrics for every unique buyer in the database. I then scaled the data and used **K-Means Clustering** (Unsupervised ML).
*   **Business Impact:** The algorithm successfully grouped the customer base into 4 distinct behavioral segments (e.g., 'Champions', 'At-Risk', 'Recent Customers'), allowing the marketing team to run highly targeted email campaigns.

### [Phase 4: Customer Feedback (Ensemble Sentiment Analysis)](./project_4_sentiment_analysis)
Finally, quantitative sales numbers don't tell the whole story—customer feedback does. I wanted to see if I could automate the reading of product reviews.
*   **What I did:** I pulled a massive dataset of real Amazon shoe reviews. I applied deep NLP text-cleaning using **NLTK** (RegEx, custom Stop Words, WordNet Lemmatization). To push accuracy to the absolute limit, I built a Master Ensemble model utilizing a **Voting Classifier** that combined **XGBoost**, a Bagged **LinearSVC**, and **Logistic Regression**.
*   **Business Impact:** The model parses unstructured text and classifies sentiment with **87.7% accuracy** (the theoretical ceiling for classical ML on this data), and generates clean Word Clouds to instantly identify product pain-points.

---

## 🛠️ The Tech Stack I Used
*   **Data Manipulation:** `pandas`, `numpy`
*   **Machine Learning:** `scikit-learn`, `xgboost`
*   **Natural Language Processing:** `nltk`, Hugging Face `datasets`
*   **Data Visualization:** `matplotlib`, `seaborn`, `plotly`
*   **Web App/Dashboard:** `streamlit`

---

## 🚀 How to Run the Code

If you'd like to run any of these projects locally:

1. Clone the repository:
   ```bash
   git clone https://github.com/peeyushagarwal2004/Fashion-Retail-Analytics.git
   cd Fashion-Retail-Analytics
   ```
2. Install the dependencies:
   ```bash
   pip install pandas numpy matplotlib seaborn plotly streamlit scikit-learn xgboost nltk wordcloud datasets
   ```
3. Navigate into any phase's folder and run the scripts. For example, to view the dashboard:
   ```bash
   cd project_1_eda_dashboard
   streamlit run app.py
   ```
