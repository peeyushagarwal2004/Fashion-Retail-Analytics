# Project 2: Inventory Demand Forecasting & Optimization

## 📋 Objective

Simulate ElixirIQ's **Inventory Intelligence** module by forecasting product demand using time-series analysis and calculating optimal inventory metrics to prevent stockouts and reduce holding costs.

## 🔍 Key Business Questions Addressed

1. **Demand Forecasting:** Can we predict future weekly sales volume for our top-performing category using historical data and seasonality trends?
2. **Safety Stock:** How much buffer inventory do we need to absorb sudden demand spikes or supplier delays?
3. **Reorder Point (ROP):** At what exact stock level should we automatically trigger a purchase order to the supplier?
4. **Economic Order Quantity (EOQ):** What is the optimal number of units to order that minimizes both ordering costs and warehousing/holding costs?

## 🧰 Tools & Techniques

| Tool/Technique | Purpose |
|---|---|
| Pandas & NumPy | Daily/weekly time-series aggregation |
| `statsmodels` | Holt-Winters Exponential Smoothing (Time Series Forecasting) |
| Inventory Math | Algorithms for Safety Stock, ROP, and EOQ |
| Matplotlib | Visualizing forecasts and inventory policies |

## 🏗️ Methodology

### 1. Time Series Forecasting (Holt-Winters)
We aggregated daily sales into weekly volumes to smooth noise. We applied **Holt-Winters Exponential Smoothing** with an additive seasonal component (52-week period) because fashion retail shows strong annual seasonality (e.g., Diwali spikes, end-of-season sales). The model was trained on historical data and tested on the last 12 weeks to validate accuracy via RMSE.

### 2. Inventory Optimization Metrics
For the top 5 SKUs in the best-selling category, we calculated:
*   **Safety Stock:** `(Max Daily Sales × Max Lead Time) - (Avg Daily Sales × Avg Lead Time)`
*   **Reorder Point (ROP):** `(Avg Daily Sales × Avg Lead Time) + Safety Stock`
*   **EOQ:** `sqrt((2 × Annual Demand × Ordering Cost) / Annual Holding Cost)`

*Assumptions:* Lead time = 14 days (avg) to 21 days (max). Ordering cost = ₹5000/order. Holding cost = 20% of item cost annually.

## 💡 Key Insights (Example: Ethnic Wear)

- **Seasonality is predictable:** The Holt-Winters model successfully captured the October-November peaks, projecting the upcoming season's demand curve.
- **Safety Stock is heavily influenced by max demand spikes:** Products with extreme one-off bulk orders (often Wholesale) require disproportionately higher Safety Stock (~1,500+ units) compared to steady-selling DTC products.
- **EOQ limits over-ordering:** While Reorder Points are high (to cover the lead time + safety buffer), the Optimal Order Quantity (EOQ) stays around ~90-100 units per order to keep expensive inventory holding costs low.

## ▶️ How to Run

```bash
# 1. Install statsmodels if not already installed
pip install statsmodels

# 2. Run the forecasting script
python forecasting.py
```
*(Outputs will be printed to the console and plots saved to the `plots/` directory).*
