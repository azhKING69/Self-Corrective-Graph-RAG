import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from llama_index.embeddings.huggingface import HuggingFaceEmbedding

# Connect to local Qdrant container
client = QdrantClient("http://localhost:6333")
COLLECTION_NAME = "is_codes"

# Using BGE-m3 (free, open source, highly rated for technical text)
print("Loading BGE-m3 Embedding Model (This may take a moment on first run)...")
embed_model = HuggingFaceEmbedding(model_name="BAAI/bge-m3")

def setup_qdrant():
    """Creates the collection if it doesn't exist."""
    collections = client.get_collections().collections
    if not any(c.name == COLLECTION_NAME for c in collections):
        print(f"Creating collection '{COLLECTION_NAME}'...")
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=1024, distance=Distance.COSINE),
        )
    else:
        print(f"Collection '{COLLECTION_NAME}' already exists.")

def index_parsed_data():
    project_root = Path(__file__).resolve().parent.parent.parent
    parsed_dir = project_root / "data" / "parsed_llamaparse"
    
    if not parsed_dir.exists():
        print("No parsed data found! Run ingest_pdfs.py first.")
        return
        
    json_files = list(parsed_dir.glob("*_parsed.json"))
    
    for json_file in json_files:
        print(f"\nIndexing {json_file.name} into Qdrant...")
        with open(json_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)
            
        points = []
        for idx, chunk in enumerate(chunks):
            text = chunk.get("text", "")
            if not text.strip():
                continue
                
            # Create a unique ID combining code, clause, and index
            code = chunk.get("source_code", "unknown").replace(" ", "_")
            chunk_id = f"{code}_{idx}"
            
            # Generate Embedding (dense vector)
            vector = embed_model.get_text_embedding(text)
            
            # Create Point with Payload (Metadata)
            points.append(
                PointStruct(
                    id=idx + hash(code) % 1000000, # Simplified int ID for Qdrant
                    vector=vector,
                    payload=chunk
                )
            )
            
        if points:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            print(f"✅ Successfully inserted {len(points)} chunks into Qdrant!")

if __name__ == "__main__":
    setup_qdrant()
    index_parsed_data()
