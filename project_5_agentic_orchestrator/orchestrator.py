import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate
from tools import get_inventory_forecast, get_customer_segment, get_product_sentiment, draft_purchase_order

# Load environment variables (API Keys)
load_dotenv()

def run_orchestrator():
    print("🤖 Initializing ElixirIQ Agentic Orchestrator...")
    
    # 1. Initialize the LLM (Requires OPENAI_API_KEY in .env file)
    # Using gpt-4o for complex cross-domain reasoning
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # 2. Define the tools the agent has access to
    tools = [
        get_inventory_forecast, 
        get_customer_segment, 
        get_product_sentiment, 
        draft_purchase_order
    ]
    
    # 3. Create the Agent Prompt
    prompt = ChatPromptTemplate.from_messages([
        ("system", """You are the ElixirIQ Autonomous Orchestrator Agent. 
        Your job is to synthesize data across different machine learning models (Inventory Forecasts, Customer RFM Segments, and NLP Sentiment) to make safe, intelligent business decisions.
        
        Always follow this thought process:
        1. Gather all necessary context using your tools.
        2. Reason about how the different signals interact (e.g., high demand but terrible sentiment is a red flag).
        3. Take action (e.g., draft a purchase order) OR recommend a strategy.
        4. Explain your final reasoning clearly to the stakeholders."""),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}"),
    ])
    
    # 4. Build the Agent
    agent = create_tool_calling_agent(llm, tools, prompt)
    
    # 5. Create the Executor (Verbose=True allows us to see the "Decision Trace")
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)
    
    # 6. The Business Scenario
    scenario = """
    A high-priority alert just came in. Customer 'CUST-8829' just tried to buy 'SHOE-AIR-MAX' but complained it was out of stock. 
    Look up the customer's segment, the inventory forecast for that shoe, and the recent product sentiment. 
    Synthesize these three ML signals and take the appropriate business action.
    """
    
    print("\n📩 [INCOMING ALERT]:", scenario.strip())
    print("-" * 50)
    
    # Run the agent
    response = agent_executor.invoke({"input": scenario})
    
    print("\n✅ [FINAL AGENT RECOMMENDATION]:")
    print(response['output'])

if __name__ == "__main__":
    # Check for API key before running
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ ERROR: OPENAI_API_KEY not found.")
        print("Please create a .env file in this directory and add your key: OPENAI_API_KEY='sk-...'")
    else:
        run_orchestrator()
