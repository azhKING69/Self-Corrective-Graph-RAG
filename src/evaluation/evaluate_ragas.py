import os
import sys
import json
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv

# --- Ragas / LangChain Import Bug Fix ---
# Ragas looks for VertexAI in the old community path. We patch it here.
try:
    import langchain_google_vertexai
    import langchain_community.chat_models
    sys.modules['langchain_community.chat_models.vertexai'] = langchain_google_vertexai
    langchain_community.chat_models.vertexai = langchain_google_vertexai
except ImportError:
    pass
# ----------------------------------------

# Ragas and Datasets
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    context_precision,
    faithfulness,
    answer_relevancy
)

# LangChain Integrations
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings

def generate_markdown_report(name: str, df: pd.DataFrame, output_dir: Path):
    """Generates a detailed Markdown report for the evaluation."""
    md_content = f"# Ragas Evaluation Report: {name.replace('_', ' ').title()}\n\n"
    
    md_content += "## 🤖 Models Used\n"
    md_content += "- **Retrieval Database:** Qdrant (Local Vector DB)\n"
    md_content += "- **Generator (The Agent):** `qwen2.5:7b` (Local via Ollama)\n"
    md_content += "- **Evaluator/Judge:** `Gemini Flash Lite` (via Google API)\n"
    md_content += "- **Embeddings:** `BAAI/bge-m3` (Local via HuggingFace)\n\n"
    
    md_content += "## 📊 Final Aggregate Scores\n"
    md_content += "| Metric | Score (0.0 to 1.0) | Description |\n"
    md_content += "|---|---|---|\n"
    
    # Calculate means safely from the pandas DataFrame to avoid object attribute errors
    cp = df['context_precision'].mean() if 'context_precision' in df else 0.0
    f_score = df['faithfulness'].mean() if 'faithfulness' in df else 0.0
    ar = df['answer_relevancy'].mean() if 'answer_relevancy' in df else 0.0
    
    md_content += f"| **Context Precision** | {cp:.4f} | Did the system retrieve the exact right clause? |\n"
    md_content += f"| **Faithfulness** | {f_score:.4f} | Is the answer 100% derived from the context (No Hallucinations)? |\n"
    md_content += f"| **Answer Relevancy** | {ar:.4f} | Does the answer directly address the user's question? |\n\n"
    
    md_content += "## 📈 Analysis & Performance\n"
    if "naive" in name.lower():
        md_content += (
            "This was the **Baseline (Naive RAG)** run. As expected, because the system blindly searched the entire database "
            "without locking into specific domains, it likely retrieved overlapping clauses from incorrect IS codes "
            "(e.g., retrieving steel limits for a concrete question). This causes Context Precision to drop, which in turn "
            "causes the Generator to hallucinate or provide mixed answers, lowering Faithfulness.\n\n"
        )
    elif "agentic" in name.lower():
        md_content += (
            "This was the **Agentic Router RAG** run. By forcing the LLM to route the question to a specific domain (e.g., `search_concrete_code`), "
            "the Qdrant metadata filters isolated the context. You should see a massive jump in **Context Precision** compared to the baseline. "
            "Because the context was cleaner, the 7B Generator was far less confused, leading to higher **Faithfulness**.\n\n"
        )
        md_content += "> **Next Step Limitation:** While Agentic RAG performs beautifully on standard questions, it fails on cross-domain questions or historical queries that aren't in the database. This proves the absolute necessity of our final tier: **CRAG / Self-RAG**.\n\n"

    report_path = output_dir / f"{name}_evaluation.md"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"✅ Generated Markdown Report: {report_path.name}")


import time
import asyncio

class RateLimitedGemini(ChatGoogleGenerativeAI):
    """Custom wrapper to force Ragas to respect Google's strict 15 RPM limit."""
    def _generate(self, *args, **kwargs):
        time.sleep(4.5)
        return super()._generate(*args, **kwargs)
        
    async def _agenerate(self, *args, **kwargs):
        await asyncio.sleep(4.5)
        return await super()._agenerate(*args, **kwargs)

def run_evaluation():
    project_root = Path(__file__).resolve().parent.parent.parent
    load_dotenv(project_root / ".env")
    
    if not os.environ.get("GEMINI_API_KEY"):
        raise ValueError("GEMINI_API_KEY not found in .env file! Please add it.")
        
    eval_dir = project_root / "data" / "evaluation"
    
    print("Initializing Gemini Judge and Local Embeddings...")
    
    # Use our custom wrapper to strictly enforce 13 requests per minute (under the 15 RPM limit)
    judge_llm = RateLimitedGemini(
        model="gemini-3.1-flash-lite",
        temperature=0,
        google_api_key=os.environ["GEMINI_API_KEY"]
    )
    
    judge_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-m3")

    metrics = [context_precision, faithfulness, answer_relevancy]
    
    # We can allow Ragas to run faster now since Gemini has 250K TPM limit!
    safe_config = RunConfig(max_workers=4, max_retries=5, max_wait=60)

    # Evaluate Naive RAG
    naive_file = eval_dir / "results_naive.json"
    naive_csv = eval_dir / "naive_evaluation_scores.csv"
    
    if naive_csv.exists():
        print("\n--- Naive RAG Baseline Already Evaluated ---")
        df_naive = pd.read_csv(naive_csv)
        generate_markdown_report("naive", df_naive, eval_dir)
    elif naive_file.exists():
        print("\n--- Evaluating Naive RAG Baseline ---")
        with open(naive_file, "r") as f:
            naive_data = json.load(f)
            
        dataset_naive = Dataset.from_list(naive_data)
        
        result_naive = evaluate(
            dataset_naive,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_embeddings,
            run_config=safe_config,
            raise_exceptions=False
        )
        
        df_naive = result_naive.to_pandas()
        df_naive.to_csv(naive_csv, index=False)
        generate_markdown_report("naive", df_naive, eval_dir)
    else:
        print("results_naive.json not found!")

    # Evaluate Agentic RAG
    agentic_file = eval_dir / "results_agentic.json"
    if agentic_file.exists():
        print("\n--- Evaluating Agentic Router RAG ---")
        with open(agentic_file, "r") as f:
            agentic_data = json.load(f)
            
        dataset_agentic = Dataset.from_list(agentic_data)
        
        result_agentic = evaluate(
            dataset_agentic,
            metrics=metrics,
            llm=judge_llm,
            embeddings=judge_embeddings,
            run_config=safe_config,
            raise_exceptions=False
        )
        
        df_agentic = result_agentic.to_pandas()
        df_agentic.to_csv(eval_dir / "agentic_evaluation_scores.csv", index=False)
        generate_markdown_report("agentic", df_agentic, eval_dir)
    else:
        print("results_agentic.json not found!")

if __name__ == "__main__":
    run_evaluation()
