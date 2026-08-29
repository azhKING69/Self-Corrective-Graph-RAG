import asyncio
from pathlib import Path
import sys
from dotenv import load_dotenv

project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from llama_parse import LlamaParse
from scripts.ingest_pdfs import parse_and_chunk_pdf

load_dotenv()

async def run_ingestion_remaining():
    codes_dir = project_root / "codes"
    parsed_dir = project_root / "data" / "parsed_llamaparse"
    
    # The files we already processed
    already_done = ["IS456", "IS800", "IS875-Part3"]
    
    pdf_files = []
    for f in codes_dir.glob("*.pdf"):
        if not any(p in f.name for p in already_done):
            pdf_files.append(f)
            
    print(f"Found {len(pdf_files)} REMAINING PDF files to process with LlamaParse.")
    
    parser = LlamaParse(
        result_type="markdown",
        system_prompt=(
            "This is an Indian Standard engineering code. "
            "Extract text carefully. Keep all clauses clearly headed. "
            "Extract mathematical formulas exactly as they appear. "
            "Format tables as clean markdown tables. "
            "Ignore and remove watermarks like 'SUPPLIED BY BOOK SUPPLY BUREAU'."
        )
    )
    
    all_chunks = []
    for pdf_path in pdf_files:
        chunks = await parse_and_chunk_pdf(pdf_path, parser, parsed_dir)
        all_chunks.extend(chunks)
        
    print(f"\n=== Remaining LlamaParse Ingestion Complete ===")
    print(f"Total markdown chunks across remaining files: {len(all_chunks)}")

if __name__ == "__main__":
    asyncio.run(run_ingestion_remaining())
