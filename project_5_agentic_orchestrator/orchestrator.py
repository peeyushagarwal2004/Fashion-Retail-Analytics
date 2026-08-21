import os
from dotenv import load_dotenv
from typing import Annotated
from typing_extensions import TypedDict

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.checkpoint.memory import MemorySaver

from tools import get_inventory_forecast, get_customer_segment, get_product_sentiment, draft_purchase_order

# Load API Keys
load_dotenv()

# 1. Define the LangGraph State
class State(TypedDict):
    messages: Annotated[list, add_messages]

def run_langgraph_orchestrator():
    print("🤖 Initializing LangGraph Agentic Orchestrator with HITL...")
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # 2. Bind tools to the LLM
    tools = [get_inventory_forecast, get_customer_segment, get_product_sentiment, draft_purchase_order]
    llm_with_tools = llm.bind_tools(tools)
    
    # 3. Define the Agent Node
    def chatbot(state: State):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}
    
    # 4. Build the StateGraph
    graph_builder = StateGraph(State)
    graph_builder.add_node("chatbot", chatbot)
    
    # Add the ToolNode (Executes the tools)
    tool_node = ToolNode(tools=[get_inventory_forecast, get_customer_segment, get_product_sentiment, draft_purchase_order])
    graph_builder.add_node("tools", tool_node)
    
    # 5. Define Routing (If LLM wants to use a tool, go to 'tools', else 'END')
    graph_builder.add_conditional_edges(
        "chatbot",
        tools_condition,
    )
    graph_builder.add_edge("tools", "chatbot")
    graph_builder.add_edge(START, "chatbot")
    
    # 6. Set up the Human-In-The-Loop (HITL) Checkpointer
    # This saves the state and allows us to freeze execution before dangerous actions.
    memory = MemorySaver()
    
    # Compile the graph, explicitly interrupting BEFORE any tool is executed 
    # to demonstrate the HITL capability.
    graph = graph_builder.compile(
        checkpointer=memory,
        interrupt_before=["tools"]
    )
    
    # 7. The Business Scenario
    config = {"configurable": {"thread_id": "1"}}
    
    system_prompt = SystemMessage(content="""You are the ElixirIQ Autonomous Orchestrator Agent. 
    Synthesize Inventory Forecasts, Customer RFM Segments, and NLP Sentiment to make business decisions. 
    Use your tools to gather data, then use the draft_purchase_order tool if a reorder is needed.""")
    
    user_prompt = HumanMessage(content="Customer 'CUST-8829' tried to buy 'SHOE-AIR-MAX' but it was out of stock. Look up the data and take action.")
    
    print("\n📩 [INCOMING ALERT]:", user_prompt.content)
    print("-" * 50)
    
    # 8. Run the Graph (It will pause at the interrupt)
    for event in graph.stream({"messages": [system_prompt, user_prompt]}, config):
        for value in event.values():
            if "messages" in value:
                print("🧠 Agent Reasoning:", value["messages"][-1].content)
                
    # 9. Human-In-The-Loop Approval
    snapshot = graph.get_state(config)
    if snapshot.next:
        print("\n" + "="*50)
        print("⏸️ [HUMAN-IN-THE-LOOP INTERRUPT]")
        print("The agent wants to execute a tool (e.g., querying data or drafting a PO).")
        print("Next node to execute:", snapshot.next)
        print("="*50)
        
        approval = input("Type 'y' to approve the agent's action and continue: ")
        
        if approval.lower() == 'y':
            # Resume the graph from where it was paused
            for event in graph.stream(None, config):
                for value in event.values():
                    if "messages" in value:
                        print("🛠️ Tool/Agent Output:", value["messages"][-1].content)
        else:
            print("🛑 Action denied by Human. Halting execution.")

if __name__ == "__main__":
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ ERROR: OPENAI_API_KEY not found in .env")
    else:
        run_langgraph_orchestrator()
