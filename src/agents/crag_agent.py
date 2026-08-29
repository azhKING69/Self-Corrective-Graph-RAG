import os
import json
from typing import TypedDict, List
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient
from langgraph.graph import StateGraph, START, END
from langchain_community.tools import DuckDuckGoSearchRun

# ---------------------------------------------------------
# 1. SETUP CONNECTIONS
# ---------------------------------------------------------
qdrant_client = QdrantClient("http://localhost:6333")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name="is_codes",
    embedding=embeddings,
    content_payload_key="text",
    metadata_payload_key="metadata",
)

llm_generator = ChatOllama(model="qwen2.5:7b", temperature=0)
# For strict True/False grading, we use JSON mode or strict parsing
llm_grader = ChatOllama(model="qwen2.5:7b", temperature=0, format="json")

web_search_tool = DuckDuckGoSearchRun()

# ---------------------------------------------------------
# 2. DEFINE STATE
# ---------------------------------------------------------
class GraphState(TypedDict):
    question: str
    documents: List[str]
    perform_web_search: bool
    final_answer: str

# ---------------------------------------------------------
# 3. DEFINE NODES
# ---------------------------------------------------------
def retrieve_node(state: GraphState):
    """Blindly searches the entire IS Code database (Like Naive RAG)."""
    question = state["question"]
    print(f"\n[CRAG] 🔍 Retrieving documents from Qdrant for: {question}")
    
    results = vector_store.similarity_search(query=question, k=5)
    
    documents = []
    for doc in results:
        meta = doc.metadata
        source = f"{meta.get('source_code', 'Unknown')} - Clause {meta.get('clause_number', '')}"
        documents.append(f"Source: {source}\nText: {doc.page_content}")
        
    return {"documents": documents}


def grade_documents_node(state: GraphState):
    """The safety net: Reads the retrieved documents and throws away irrelevant ones."""
    print("[CRAG] ⚖️ Grading retrieved documents for relevance...")
    question = state["question"]
    documents = state["documents"]
    
    filtered_docs = []
    
    system_prompt = (
        "You are a strict grader assessing relevance of a retrieved document to a user question. "
        "If the document contains keywords or semantic meaning related to the question, grade it as 'yes'. "
        "Otherwise, grade it as 'no'. "
        "Provide your answer as a JSON object with a single key 'score' containing strictly 'yes' or 'no'."
    )

    for doc in documents:
        prompt = f"Retrieved Document:\n{doc}\n\nUser Question: {question}\n"
        
        try:
            res = llm_grader.invoke([
                SystemMessage(content=system_prompt),
                HumanMessage(content=prompt)
            ])
            # The model outputs strict JSON because format="json"
            score = json.loads(res.content).get("score", "no").lower()
            
            if score == "yes":
                print("  -> Document is RELEVANT. Keeping it.")
                filtered_docs.append(doc)
            else:
                print("  -> Document is IRRELEVANT. Throwing it away.")
                
        except Exception as e:
            # Fallback in case of JSON failure
            print(f"  -> Grader failed to parse. Dropping document. Error: {e}")

    # If ALL documents were irrelevant, we must search the web!
    web_search = len(filtered_docs) == 0
    if web_search:
        print("[CRAG] ⚠️ All local documents were irrelevant! Triggering Web Search Fallback.")

    return {"documents": filtered_docs, "perform_web_search": web_search}


def web_search_node(state: GraphState):
    """Falls back to DuckDuckGo if Qdrant failed us."""
    question = state["question"]
    print(f"[CRAG] 🌐 Searching DuckDuckGo for: {question}")
    
    # We strictly format the web search to look for Indian Standards
    search_query = f"Indian Standard IS Code engineering {question}"
    web_results = web_search_tool.invoke(search_query)
    
    documents = state["documents"]
    documents.append(f"Source: DuckDuckGo Web Search\nText: {web_results}")
    
    return {"documents": documents}


def generate_node(state: GraphState):
    """Generates the final answer from whatever context survived (Qdrant or Web)."""
    print("[CRAG] ✍️ Synthesizing final answer...")
    question = state["question"]
    documents = state["documents"]
    
    formatted_context = "\n\n".join(documents)
    
    sys_msg = SystemMessage(
        content=(
            "You are an expert structural engineer. Answer the user's question based strictly on the provided context. "
            "Cite the specific IS Code or Web Source in your answer. "
            "If the information is not present, say 'I could not find the answer.'"
        )
    )
    
    human_msg = HumanMessage(
        content=f"Question: {question}\n\nContext:\n{formatted_context}"
    )
    
    response = llm_generator.invoke([sys_msg, human_msg])
    
    return {"final_answer": response.content}


# ---------------------------------------------------------
# 4. CONDITIONAL EDGES
# ---------------------------------------------------------
def decide_to_generate(state: GraphState):
    """Decides whether to go to Web Search or Generation."""
    if state["perform_web_search"]:
        return "websearch"
    else:
        return "generate"


# ---------------------------------------------------------
# 5. BUILD GRAPH
# ---------------------------------------------------------
workflow = StateGraph(GraphState)

workflow.add_node("retrieve", retrieve_node)
workflow.add_node("grade", grade_documents_node)
workflow.add_node("websearch", web_search_node)
workflow.add_node("generate", generate_node)

workflow.add_edge(START, "retrieve")
workflow.add_edge("retrieve", "grade")
workflow.add_conditional_edges(
    "grade",
    decide_to_generate,
    {
        "websearch": "websearch",
        "generate": "generate"
    }
)
workflow.add_edge("websearch", "generate")
workflow.add_edge("generate", END)

crag_app = workflow.compile()

def crag_answer(question: str):
    """Helper function to run the CRAG agent and format output identically to Naive RAG."""
    final_state = crag_app.invoke({"question": question})
    return {
        "answer": final_state["final_answer"],
        "contexts": final_state["documents"]
    }
