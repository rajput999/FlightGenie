import streamlit as st
import json
from typing import List, Dict, Any, TypedDict, Literal, Optional
from datetime import datetime, timedelta

# LangChain/LangGraph imports
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage
from langchain_core.output_parsers import JsonOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain.tools import tool

# Import from our modules
from schemas import FlightSearchInput, AgentState, ToolCall, Itinerary
from tools import search_flights, TOOLS
from utils import parse_date, get_iata_code
from config import SERPAPI_KEY, GOOGLE_API_KEY, OPENAI_API_KEY

# -----------------------------
# 1. AI Model Setup
# -----------------------------
llm = ChatGoogleGenerativeAI(
    model="gemini-1.5-flash",
    google_api_key=GOOGLE_API_KEY,
    temperature=0
)
# llm = ChatOpenAI(
#     model_name="gpt-3.5-turbo",
#     openai_api_key=OPENAI_API_KEY,
#     temperature=0
# )

# Bind tools to the LLM
llm_with_tools = llm.bind_tools(TOOLS)

# -----------------------------
# 2. Graph Nodes
# -----------------------------
def call_model(state: AgentState):
    """Node to call the AI model and get a response."""
    messages = state["messages"]
    
    # Get response from model
    response = llm_with_tools.invoke(messages)
    
    # Add AI message to state
    state["messages"].append(response)
    
    return state

def execute_tools(state: AgentState):
    """Node to execute tools based on AI model's decision."""
    last_message = state["messages"][-1]
    
    # Check if the AI wants to use tools
    if hasattr(last_message, 'tool_calls') and last_message.tool_calls:
        for tool_call in last_message.tool_calls:
            # Find the right tool
            tool_to_use = next((tool for tool in TOOLS if tool.name == tool_call["name"]), None)
            
            if tool_to_use:
                # Execute the tool
                result = tool_to_use.invoke(tool_call["args"])
                
                # Add tool response to messages
                state["messages"].append({
                    "role": "tool",
                    "content": json.dumps(result),
                    "name": tool_call["name"],
                    "tool_call_id": tool_call["id"]
                })
                
                # Update state based on tool results
                if tool_call["name"] == "search_flights" and result.get("status") == "success":
                    state["flight_options"] = result.get("options", [])
                elif tool_call["name"] == "hold_flight" and result.get("status") == "success":
                    state["current_hold"] = result
    
    return state

def should_continue(state: AgentState):
    """Decision function to determine if we should continue or end."""
    last_message = state["messages"][-1]
    
    # If the AI didn't call any tools, we're done
    if not hasattr(last_message, 'tool_calls') or not last_message.tool_calls:
        return "end"
    
    return "continue"

# -----------------------------
# 3. Graph Construction
# -----------------------------
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("call_model", call_model)
workflow.add_node("execute_tools", execute_tools)

# Set entry point
workflow.set_entry_point("call_model")

# Add edges
workflow.add_conditional_edges(
    "call_model",
    should_continue,
    {
        "continue": "execute_tools",
        "end": END
    }
)

workflow.add_edge("execute_tools", "call_model")

# Compile the graph
app = workflow.compile()

# -----------------------------
# 4. Streamlit UI
# -----------------------------
st.set_page_config(page_title="Flight Booking Assistant", page_icon="✈️", layout="wide")
st.title("✈️ Flight Booking Assistant")

# Initialize session state
today = datetime.now().date()
if "flight_options" not in st.session_state:
    st.session_state.flight_options = []
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content=f"""
        You are a flight booking assistant. Your primary tool is search_flights which:
        1. Accepts city names or airport codes (e.g., "Kolkata" or "CCU")
        2. Automatically converts city names to IATA airport codes
        3. Accepts dates in various formats (e.g., "tomorrow", "25th September", "2024-08-15")
        4. Handles both one-way and round-trip searches
        
        When users ask for flights:
        - Extract origin, destination, dates, and passenger count from their query
        - If dates aren't specified, ask for clarification
        - Use the search_flights tool with the extracted parameters
        - Present the results clearly to the user. The flight options should include airline name, flight number, departure and arrival times, duration, and price.
        - Refer to the flight options: {st.session_state.flight_options if st.session_state.flight_options else 'No options available yet'}
        
        Current date is {today}
        """),
        AIMessage(content="Hello! I'm your flight booking assistant. How can I help you find flights today?")
    ]
if "current_hold" not in st.session_state:
    st.session_state.current_hold = {}
if "passenger_info" not in st.session_state:
    st.session_state.passenger_info = {}
if "last_api_params" not in st.session_state:
    st.session_state.last_api_params = None
if "last_api_response" not in st.session_state:
    st.session_state.last_api_response = None
if "origin_iata" not in st.session_state:
    st.session_state.origin_iata = None
if "destination_iata" not in st.session_state:
    st.session_state.destination_iata = None

# Create two columns for the main layout
col1, col2 = st.columns([2, 1])

with col1:
    # Display chat messages
    for message in st.session_state.messages:
        if isinstance(message, SystemMessage):
            continue  # Skip system messages
        elif isinstance(message, AIMessage):
            with st.chat_message("assistant"):
                st.markdown(message.content)
        elif isinstance(message, HumanMessage):
            with st.chat_message("user"):
                st.markdown(message.content)
        elif isinstance(message, dict) and message.get("role") == "tool":
            # Tool responses are handled in the logic, not displayed directly
            pass

    # Display flight options if available
    if st.session_state.flight_options:
        st.subheader("✈️ Available Flights")
        for i, option in enumerate(st.session_state.flight_options):
            with st.expander(f"Option {i+1}: {option.get('airline', 'Unknown')} - ₹{option.get('price', 'N/A')}"):
                st.json(option)

    # Display current hold if available
    if st.session_state.current_hold:
        st.subheader("🛡️ Current Hold")
        st.info(f"Hold Reference: {st.session_state.current_hold.get('hold_ref', 'N/A')}")
        st.info(f"Expires: {st.session_state.current_hold.get('expires_at', 'N/A')}")

    # Chat input
    if prompt := st.chat_input("What would you like to do?"):
        # Add user message to chat history
        st.session_state.messages.append(HumanMessage(content=prompt))
        
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        
        # Run the graph
        state = {
            "messages": st.session_state.messages,
            "flight_options": st.session_state.flight_options,
            "current_hold": st.session_state.current_hold,
            "passenger_info": st.session_state.passenger_info
        }
        
        # Execute the agent
        result = app.invoke(state)
        
        # Update session state
        st.session_state.messages = result["messages"]
        st.session_state.flight_options = result["flight_options"]
        st.session_state.current_hold = result["current_hold"]
        st.session_state.passenger_info = result["passenger_info"]
        
        # Display AI response
        with st.chat_message("assistant"):
            # Get the last AI message
            ai_messages = [msg for msg in result["messages"] if isinstance(msg, AIMessage)]
            if ai_messages:
                st.markdown(ai_messages[-1].content)
        
        # Rerun to update the UI
        st.rerun()

with col2:
    st.sidebar.title("🔧 API Debug Information")
    
    if hasattr(st.session_state, 'origin_iata') and hasattr(st.session_state, 'destination_iata'):
        st.sidebar.subheader("IATA Code Conversion")
        st.sidebar.write(f"Origin: {st.session_state.get('origin_iata', 'N/A')}")
        st.sidebar.write(f"Destination: {st.session_state.get('destination_iata', 'N/A')}")

    if st.session_state.last_api_params:
        st.sidebar.subheader("Last API Parameters")
        st.sidebar.json(st.session_state.last_api_params)

    if st.session_state.last_api_response:
        st.sidebar.subheader("Last API Response")
        st.sidebar.json(st.session_state.last_api_response)
    
    # Add some helpful information
    st.sidebar.markdown("---")
    st.sidebar.subheader("💡 Tips")
    st.sidebar.info("""
    You can ask me things like:
    - "Find flights from Kolkata to Delhi tomorrow"
    - "Search for flights to Mumbai next week"
    - "I need a flight from Bangalore to Chennai on 25th September"
    """)
    
    # Add a reset button
    if st.sidebar.button("🔄 Reset Conversation"):
        st.session_state.messages = [
            SystemMessage(content=f"""
            You are a flight booking assistant. Your primary tool is search_flights which:
            1. Accepts city names or airport codes (e.g., "Kolkata" or "CCU")
            2. Automatically converts city names to IATA airport codes
            3. Accepts dates in various formats (e.g., "tomorrow", "25th September", "2024-08-15")
            4. Handles both one-way and round-trip searches
            
            When users ask for flights:
            - Extract origin, destination, dates, and passenger count from their query
            - If dates aren't specified, ask for clarification
            - Use the search_flights tool with the extracted parameters
            - Present the results clearly to the user
            
            Current date is {today}
            """),
            AIMessage(content="Hello! I'm your flight booking assistant. How can I help you find flights today?")
        ]
        st.session_state.flight_options = []
        st.session_state.current_hold = {}
        st.session_state.passenger_info = {}
        st.session_state.last_api_params = None
        st.session_state.last_api_response = None
        st.session_state.origin_iata = None
        st.session_state.destination_iata = None
        st.rerun()

if __name__ == "__main__":
    # This is needed for running the script directly
    pass