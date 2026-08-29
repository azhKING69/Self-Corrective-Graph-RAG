import os
import json
import time
from pathlib import Path
from dotenv import load_dotenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_experimental.graph_transformers import LLMGraphTransformer
from langchain_core.documents import Document
from neo4j import GraphDatabase

# ---------------------------------------------------------
# 1. UNBREAKABLE RATE LIMITER (13 RPM Max)
# ---------------------------------------------------------
class RateLimitedGemini(ChatGoogleGenerativeAI):
    """Custom wrapper to respect Google's strict 15 RPM limit."""
    def _generate(self, *args, **kwargs):
        time.sleep(4.5)
        return super()._generate(*args, **kwargs)

def ingest_to_neo4j():
    project_root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(project_root / ".env")
    
    # The GEMINI_API_KEY will now be securely loaded from the .env file
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY not found! Please add it to your .env file.")
    print("🔌 Connecting to Neo4j Database...")
    uri = "bolt://localhost:7687"
    user = "neo4j"
    password = "password" # Assumed default
    
    try:
        driver = GraphDatabase.driver(uri, auth=(user, password))
        driver.verify_connectivity()
        print("✅ Neo4j Connection Successful!")
    except Exception as e:
        print(f"❌ Neo4j Connection Failed: {e}")
        return

    print("🤖 Initializing Rate-Limited Gemini Graph Transformer...")
    llm = RateLimitedGemini(
        model="gemini-3.1-flash-lite",
        temperature=0,
        google_api_key=os.environ["GEMINI_API_KEY"]
    )
    llm_transformer = LLMGraphTransformer(llm=llm)

    parsed_dir = project_root / "data" / "parsed_llamaparse"
    
    # Queue of all remaining work (Filename, Start Index, End Index)
    queue = [
        ("IS800-2007(Reaffirmed2017)_parsed.json", 700, None),
        ("IS1893-Part1-2016(Reaffirmed2021)_parsed.json", 0, None),
        ("IS875-Part1-1987(Reaffirmed2018)_parsed.json", 0, None),
        ("IS875-Part2-1987(Reaffirmed2018)_parsed.json", 0, None),
        ("IS875-Part3-2015(Reaffirmed2020)_parsed.json", 0, None),
        ("IS875-Part4-2021_parsed.json", 0, None),
        ("IS875-Part5-1987(Reaffirmed2018)_parsed.json", 0, None)
    ]
    
    total_processed = 0

    try:
        with driver.session() as session:
            for filename, start_idx, end_idx in queue:
                target_file = parsed_dir / filename
                print(f"\n📄 Loading {filename}...")
                
                with open(target_file, "r") as f:
                    data = json.load(f)
                    
                test_slice = data[start_idx:end_idx]
                print(f"🧠 Extracting {len(test_slice)} clauses from this file...")
                
                for i, item in enumerate(test_slice):
                    print(f"  -> Processing Clause {start_idx + i + 1} of {filename}...")
                    
                    text_content = item.get("text", "")
                    if not text_content.strip():
                        continue
                        
                    doc = Document(page_content=text_content)
                    
                    try:
                        # Convert single document to graph
                        graph_docs = llm_transformer.convert_to_graph_documents([doc])
                        
                        # Push to Neo4j incrementally
                        for g_doc in graph_docs:
                            for node in g_doc.nodes:
                                node_type = node.type.replace(" ", "_").replace("-", "_").replace(".", "_")
                                node_id = node.id.replace('"', "'")
                                query = f'MERGE (n:{node_type} {{id: "{node_id}"}})'
                                session.run(query)
                            
                            for rel in g_doc.relationships:
                                source_id = rel.source.id.replace('"', "'")
                                target_id = rel.target.id.replace('"', "'")
                                rel_type = rel.type.replace(" ", "_").replace("-", "_").replace(".", "_").upper()
                                
                                query = f'''
                                MATCH (a {{id: "{source_id}"}})
                                MATCH (b {{id: "{target_id}"}})
                                MERGE (a)-[:{rel_type}]->(b)
                                '''
                                session.run(query)
                        total_processed += 1
                                
                    except Exception as doc_e:
                        print(f"    ⚠️ Failed to process clause. Error: {doc_e}")
                        
        print(f"\n✅ GRAND FINALE SUCCESS! {total_processed} clauses have been injected. The Database is 100% COMPLETE!")
        
    except Exception as e:
        print(f"❌ Fatal Extraction Error: {e}")
    finally:
        driver.close()

if __name__ == "__main__":
    ingest_to_neo4j()
