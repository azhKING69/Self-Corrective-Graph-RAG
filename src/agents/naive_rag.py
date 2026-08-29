import os
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_qdrant import QdrantVectorStore
from langchain_huggingface import HuggingFaceEmbeddings
from qdrant_client import QdrantClient

# Connect to Qdrant exactly as before
qdrant_client = QdrantClient("http://localhost:6333")
embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name="is_codes",
    embedding=embeddings,
    content_payload_key="text",
    metadata_payload_key="metadata",
)

# Reverted back to Local Qwen 2.5 7B
llm = ChatOllama(model="qwen2.5:7b", temperature=0)

def naive_rag_answer(question: str):
    """
    Baseline RAG: Searches the entire database blindly, retrieves top 5 chunks,
    and asks the LLM to answer. No domain filtering, no routing.
    """
    results = vector_store.similarity_search(query=question, k=5)
    
    contexts = []
    formatted_context = ""
    for i, doc in enumerate(results):
        meta = doc.metadata
        source = f"{meta.get('source_code', 'Unknown')} - Clause {meta.get('clause_number', '')}"
        chunk_text = doc.page_content
        
        contexts.append(chunk_text)
        formatted_context += f"--- Document {i+1} [{source}] ---\n{chunk_text}\n\n"

    sys_msg = SystemMessage(
        content=(
            "You are an expert structural engineer. Answer the user's question based strictly on the provided context. "
            "Cite the specific IS Code and Clause number in your answer. "
            "If the information is not present, say 'I could not find the answer in the IS Codes.'"
        )
    )
    
    human_msg = HumanMessage(
        content=f"Question: {question}\n\nContext:\n{formatted_context}"
    )
    
    response = llm.invoke([sys_msg, human_msg])
    
    return {
        "answer": response.content,
        "contexts": contexts
    }
