import json
import os
import sys
from pathlib import Path

# Add project root to sys path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from src.agents.crag_agent import crag_answer

def run_crag_experiments():
    eval_dir = project_root / "data" / "evaluation"
    
    with open(eval_dir / "synthetic_ground_truth.json", "r") as f:
        dataset = json.load(f)
        
    # We are testing the same 15 questions we used for the Naive baseline!
    dataset = dataset[:15]
        
    results_crag = []
    
    print(f"Starting CRAG Generation for {len(dataset)} questions...")
    
    for i, item in enumerate(dataset):
        print(f"\nProcessing CRAG Question {i+1}/{len(dataset)}: {item['question'][:50]}...")
        question = item["question"]
        
        try:
            crag_res = crag_answer(question)
            results_crag.append({
                "question": question,
                "answer": crag_res["answer"],
                "contexts": crag_res["contexts"],
                "ground_truth": item["ground_truth"]
            })
            print("  [CRAG] Done")
        except Exception as e:
            print(f"  [Error CRAG]: {e}")
            
    with open(eval_dir / "results_crag.json", "w") as f:
        json.dump(results_crag, f, indent=2)
        
    print("\n✅ Experiment Complete! Saved local CRAG results for 15 questions.")

if __name__ == "__main__":
    run_crag_experiments()
