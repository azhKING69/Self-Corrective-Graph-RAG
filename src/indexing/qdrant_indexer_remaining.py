import json
from pathlib import Path
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from langchain_huggingface import HuggingFaceEmbeddings

def index_remaining_data():
    client = QdrantClient("http://localhost:6333")
    COLLECTION_NAME = "is_codes"

    print("Loading BGE-m3 Embedding Model...")
    embed_model = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

    project_root = Path(__file__).resolve().parent.parent.parent
    parsed_dir = project_root / "data" / "parsed_llamaparse"
    
    # The files that just finished in the second batch
    remaining_files = [
        "IS875-Part1-1987(Reaffirmed2018)_parsed.json",
        "IS875-Part2-1987(Reaffirmed2018)_parsed.json",
        "IS875-Part4-2021_parsed.json",
        "IS875-Part5-1987(Reaffirmed2018)_parsed.json",
        "IS1893-Part1-2016(Reaffirmed2021)_parsed.json"
    ]
    
    for filename in remaining_files:
        json_file = parsed_dir / filename
        if not json_file.exists():
            continue
            
        print(f"\nIndexing {json_file.name} into Qdrant...")
        with open(json_file, "r", encoding="utf-8") as f:
            chunks = json.load(f)
            
        points = []
        for idx, chunk in enumerate(chunks):
            text = chunk.get("text", "")
            if not text.strip():
                continue
                
            code = chunk.get("source_code", "unknown").replace(" ", "_")
            
            # Using embedding model from LangChain
            vector = embed_model.embed_query(text)
            
            points.append(
                PointStruct(
                    # Using a unique hash offset for remaining files to avoid ID collisions
                    id=idx + abs(hash(code)) % 1000000 + 500000, 
                    vector=vector,
                    payload=chunk
                )
            )
            
        if points:
            client.upsert(
                collection_name=COLLECTION_NAME,
                points=points
            )
            print(f"✅ Successfully inserted {len(points)} chunks from {filename} into Qdrant!")

if __name__ == "__main__":
    index_remaining_data()
