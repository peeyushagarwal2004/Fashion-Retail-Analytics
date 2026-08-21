# 🧠 Project 5: Agentic Orchestrator

## Overview
This module elevates the entire ElixirIQ Analytics repository from static Machine Learning to **Autonomous Agentic AI**. 

Instead of generating charts for humans to interpret, this project deploys a **LangChain Tool-Calling Agent** (powered by OpenAI) that autonomously queries the outputs of the previous three projects:
1. **Holt-Winters Forecasting** (Project 2)
2. **K-Means RFM Segmentation** (Project 3)
3. **BERT Sentiment Analysis** (Project 4)

The agent synthesizes these cross-domain signals to make complex business decisions and execute actions (e.g., triggering a Human-in-the-Loop purchase order).

## How it works (The Reasoning Trace)
If a high-value customer attempts to buy an out-of-stock item, a standard rule-based system would blindly reorder the item. 

Our **Agentic Orchestrator** is smarter:
1. `Observation`: Queries `get_customer_segment()` -> Discovers it's a 'Champion' customer.
2. `Observation`: Queries `get_inventory_forecast()` -> Discovers current stock is below Safety Stock.
3. `Observation`: Queries `get_product_sentiment()` -> Discovers BERT recently flagged a massive spike in negative sentiment due to "defective stitching".
4. `Reasoning`: The agent synthesizes these signals. Even though demand is high, reordering a defective product will alienate 'Champion' customers.
5. `Action`: The agent bypasses the automatic purchase order tool, instead drafting an alert to Quality Assurance to investigate the supplier.

## How to run
1. Install requirements:
   ```bash
   pip install langchain langchain-openai langchain-core python-dotenv
   ```
2. Create a `.env` file in this directory and add your OpenAI API Key:
   ```env
   OPENAI_API_KEY="sk-your-key-here"
   ```
3. Run the orchestrator:
   ```bash
   python orchestrator.py
   ```
