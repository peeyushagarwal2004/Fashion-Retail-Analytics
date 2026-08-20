# Project 1: Fashion Retail Sales — EDA & Interactive Dashboard

## 📋 Objective

Perform comprehensive Exploratory Data Analysis on a fashion retail sales dataset and build an interactive Streamlit dashboard — simulating the kind of analytics that powers platforms like [ElixirIQ](https://elixiriq.net/).

## 🔍 Key Questions Answered

1. **Revenue Trends**: How does revenue change over time? What seasonal patterns exist?
2. **Channel Performance**: How do DTC, Wholesale, and Showroom channels compare on revenue, margins, and returns?
3. **Category Insights**: Which product categories drive the most revenue and profit?
4. **Regional Analysis**: How does performance vary across North, South, East, and West India?
5. **Discount Impact**: Do higher discounts lead to more sales or more returns?
6. **Pareto Principle**: Do 20% of products drive 80% of revenue?
7. **Customer Patterns**: How do New, Returning, and VIP customers differ?

## 📊 Dashboard Preview

Run the dashboard to see interactive charts:

```bash
cd project_1_eda_dashboard
streamlit run app.py
```

## 🏗️ Project Structure

```
project_1_eda_dashboard/
├── app.py              ← Streamlit dashboard (interactive)
├── eda_notebook.py     ← Full EDA script (generates plots)
├── utils.py            ← Helper functions
├── plots/              ← Saved EDA charts (auto-generated)
└── README.md           ← This file
```

## 🧰 Tools & Techniques

| Tool/Technique | Purpose |
|---|---|
| Pandas | Data cleaning & manipulation |
| Matplotlib + Seaborn | Static EDA visualizations |
| Plotly | Interactive dashboard charts |
| Streamlit | Web-based dashboard |
| Pareto Analysis | 80/20 rule on product performance |
| Seasonal Decomposition | Identifying sales patterns |

## 💡 Key Insights

*(Run the EDA to discover these — sample insights below)*

- 📈 **Q4 revenue spikes** due to Diwali/festive season demand
- 🏪 **DTC channel** has the highest margins but **Wholesale** drives volume
- 👗 **Ethnic Wear** is the highest-revenue category with strong seasonal patterns
- 💰 **VIP customers** (20% of base) contribute disproportionately to revenue
- 🔄 **Footwear** has the highest return rate (~15%)

## ▶️ How to Run

```bash
# 1. Generate the dataset (if not already done)
python ../data/generate_dataset.py

# 2. Run EDA analysis (saves plots to plots/ directory)
python eda_notebook.py

# 3. Launch interactive dashboard
streamlit run app.py
```

## 📝 Dataset

See the [data README](../data/README.md) for dataset schema and generation details.
