import os
from dotenv import load_dotenv
from langchain_community.utilities import DuckDuckGoSearchAPIWrapper
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent

# 1. Initialize Search Wrapper and a custom tool
search_api = DuckDuckGoSearchAPIWrapper()

@tool
def google_search(query: str) -> str:
    """Searches the web for real-time or historical information. Use this to find weather data."""
    return search_api.run(query)

tools = [google_search]

# 2. Initialize the LLM
load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0, 
)

# 3. Create the agent
agent_executor = create_agent(llm, tools)

# 4. Execute the demo
if __name__ == "__main__":
    print("--- Starting Robust Internet Search Agent Demo ---")
    
    query = "What was the weather be like in Gurgaon from 1st July to 3rd July 2026?"
    
    print(f"User Query: {query}\n")
    print("Agent is negotiating with Groq and searching the web...\n")
    
    inputs = {"messages": [("user", query)]}
    
    # Run the agent
    response = agent_executor.invoke(inputs)
    
    print("--- Final Answer ---")
    print(response["messages"][-1].content)