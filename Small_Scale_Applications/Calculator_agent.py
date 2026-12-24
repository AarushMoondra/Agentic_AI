import os
from dotenv import load_dotenv
from langchain_core.tools import tool
from langchain_groq import ChatGroq
from langchain.agents import create_agent

# 1. Define a custom tool
@tool
def multiply_numbers(a: float, b: float) -> float:
    """Multiplies two numbers together. Use this for any multiplication task."""
    return a * b

tools = [multiply_numbers]

# 2. Initialize the LLM
load_dotenv()

llm = ChatGroq(
    model="llama-3.3-70b-versatile", 
    temperature=0,
)

# 3. Create the Agent 
agent_executor = create_agent(llm, tools)

# 4. Execute live demo
if __name__ == "__main__":
    print("--- Starting Modern Agentic Demo ---")
    
    inputs = {"messages": [("user", "What is 4325.5 multiplied by 12.3?")]}
    
    response = agent_executor.invoke(inputs)
    
    print("\nFinal Answer:", response["messages"][-1].content)