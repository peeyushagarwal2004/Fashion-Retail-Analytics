# 🧠 Project 5: Agentic Orchestrator (LangGraph)

## Overview
This module elevates the entire ElixirIQ Analytics repository from static Machine Learning to **Autonomous Agentic AI**. 

Instead of generating charts for humans to interpret, this project deploys a **LangGraph StateGraph** (powered by OpenAI) that autonomously queries the outputs of the previous three projects:
1. **Holt-Winters Forecasting** (Project 2)
2. **K-Means RFM Segmentation** (Project 3)
3. **BERT Sentiment Analysis** (Project 4)

## True Human-in-the-Loop (HITL)
Unlike basic ChatGPT wrappers, this architecture utilizes **LangGraph's `MemorySaver` checkpointer** to create a persistent state graph. 

The graph is compiled with `interrupt_before=["tools"]`. When the LLM decides it needs to execute an action (like drafting a purchase order), the execution physically freezes. A human operator must review the agent's reasoning trace and approve the action before the state graph resumes execution.

## How to run
1. Install requirements:
   ```bash
   pip install langchain langchain-openai langchain-core langgraph python-dotenv
   ```
2. Create a `.env` file in this directory and add your OpenAI API Key:
   ```env
   OPENAI_API_KEY="sk-your-key-here"
   ```
3. Run the orchestrator:
   ```bash
   python orchestrator.py
   ```
