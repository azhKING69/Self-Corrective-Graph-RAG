import json
import random
import re
from pathlib import Path
from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage

def generate_qa():
    project_root = Path(__file__).resolve().parent.parent.parent
    parsed_dir = project_root / "data" / "parsed_llamaparse"
    eval_dir = project_root / "data" / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    
    # Initialize local LLM
    print("Connecting to local Qwen 2.5 model...")
    llm = ChatOllama(model="qwen2.5:7b", temperature=0.1)
    
    all_chunks = []
    json_files = list(parsed_dir.glob("*_parsed.json"))
    
    print("Loading chunks from parsed files...")
    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            chunks = json.load(f)
            # Filter for clauses that actually have substantial text (e.g., > 150 chars)
            valid_chunks = [c for c in chunks if len(c.get("text", "")) > 150]
            # Randomly sample 10 chunks per file (approx 60 questions total)
            sampled = random.sample(valid_chunks, min(10, len(valid_chunks)))
            all_chunks.extend(sampled)
            
    print(f"Total chunks sampled for generation: {len(all_chunks)}")
    
    dataset = []
    
    for i, chunk in enumerate(all_chunks):
        print(f"Generating Q&A {i+1}/{len(all_chunks)} (Source: {chunk.get('source_code', 'Unknown')})...")
        
        text = chunk['text']
        prompt = f"""You are a structural engineering professor testing a student. Read the following clause from an Indian Standard code.
Generate ONE highly realistic engineering question that can be answered using ONLY this text. Then provide the correct answer.

FORMAT YOUR RESPONSE EXACTLY LIKE THIS:
QUESTION: <your question>
ANSWER: <your answer>

TEXT TO USE:
{text}
"""
        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            content = response.content
            
            # Extract Question and Answer using regex
            q_match = re.search(r"QUESTION:\s*(.*?)\nANSWER:", content, re.DOTALL | re.IGNORECASE)
            a_match = re.search(r"ANSWER:\s*(.*)", content, re.DOTALL | re.IGNORECASE)
            
            if q_match and a_match:
                question = q_match.group(1).strip()
                answer = a_match.group(1).strip()
                
                dataset.append({
                    "question": question,
                    "ground_truth": answer,
                    "context": text,
                    "source_code": chunk.get("source_code", "unknown"),
                    "clause": chunk.get("clause_number", chunk.get("table_number", "unknown"))
                })
        except Exception as e:
            print(f"Failed on chunk {i}: {e}")
            
    # Save dataset
    out_file = eval_dir / "synthetic_ground_truth.json"
    with open(out_file, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2)
        
    print(f"\n✅ Successfully generated {len(dataset)} Q&A pairs!")
    print(f"Saved to {out_file}")

if __name__ == "__main__":
    generate_qa()
