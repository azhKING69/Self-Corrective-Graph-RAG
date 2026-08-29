import os
import sys
from pathlib import Path

# Add project root to sys path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.agents.router_agent import app
from langchain_core.messages import HumanMessage

def test_router():
    print("🤖 Agent: Hello! I am your AI Structural Engineering Assistant.")
    print("🤖 Agent: Ask me a question about Indian Standard Codes (e.g. Concrete, Steel, Loads, Earthquakes).")
    print("Type 'exit' or 'quit' to stop.\n")
    
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            break
            
        print("\n🤖 Agent is thinking... (Routing to correct IS Code database)")
        
        # Initial state
        state = {
            "messages": [HumanMessage(content=user_input)]
        }
        
        # Run the graph
        try:
            final_messages = []
            for event in app.stream(state):
                for key, value in event.items():
                    if key == "analyze_and_route":
                        print("   -> Deciding which code to search...")
                    elif key == "tools":
                        print("   -> Searching the Qdrant Vector Database...")
                    elif key == "generate":
                        print("   -> Reading clauses and formulating answer...")
                    
                    # Capture the messages as they flow through the graph
                    if "messages" in value:
                        final_messages = value["messages"]
            
            print("\n🤖 Final Answer:")
            if final_messages:
                print(final_messages[-1].content)
            else:
                print("No answer generated.")
            print("-" * 50 + "\n")
            
        except Exception as e:
            print(f"Error: Make sure Qdrant and Ollama are running! Details: {e}")

if __name__ == "__main__":
    test_router()
