import os
import json
import asyncio
from pathlib import Path
import sys
from dotenv import load_dotenv

# Ensure python can find our src modules
project_root = Path(__file__).resolve().parent.parent
sys.path.append(str(project_root))

from llama_parse import LlamaParse
from src.ingestion.metadata_extractor import extract_metadata_from_filename
from src.ingestion.chunker import chunk_markdown_by_clause

load_dotenv()

async def parse_and_chunk_pdf(pdf_path, parser, parsed_dir):
    print(f"\n--- Processing {pdf_path.name} ---")
    
    # 1. Extract Metadata from filename
    metadata = extract_metadata_from_filename(pdf_path.name)
    print(f"Detected Domain: {metadata['domain']}, Code: {metadata['source_code']}")
    
    # 2. Extract raw markdown using LlamaParse
    try:
        documents = await parser.aload_data(str(pdf_path))
        if not documents:
            print(f"Failed to parse {pdf_path.name}")
            return []
            
        full_markdown = "\n".join([doc.text for doc in documents])
        
        # Save raw markdown for debugging
        raw_md_path = parsed_dir / f"{pdf_path.stem}_raw.md"
        with open(raw_md_path, 'w', encoding='utf-8') as f:
            f.write(full_markdown)
            
    except Exception as e:
        print(f"Error parsing {pdf_path.name}: {e}")
        return []
        
    # 3. Chunk by markdown clauses/tables
    chunks = chunk_markdown_by_clause(full_markdown, metadata)
    print(f"Extracted {len(chunks)} structured markdown chunks from {pdf_path.name}.")
    
    # Save to individual JSON
    output_file = parsed_dir / f"{pdf_path.stem}_parsed.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, indent=2, ensure_ascii=False)
        
    return chunks

async def run_ingestion():
    codes_dir = project_root / "codes"
    parsed_dir = project_root / "data" / "parsed_llamaparse"
    
    parsed_dir.mkdir(parents=True, exist_ok=True)
    
    # Let's process the 3 most important codes first to save time on the demo
    # IS 456, IS 800, IS 875 Part 3
    priority_files = ["IS456", "IS800", "IS875-Part3"]
    
    pdf_files = []
    for f in codes_dir.glob("*.pdf"):
        if any(p in f.name for p in priority_files):
            pdf_files.append(f)
            
    print(f"Found {len(pdf_files)} priority PDF files to process with LlamaParse.")
    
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
    
    # Process sequentially to avoid rate limits
    for pdf_path in pdf_files:
        chunks = await parse_and_chunk_pdf(pdf_path, parser, parsed_dir)
        all_chunks.extend(chunks)
        
    print(f"\n=== LlamaParse Ingestion Complete ===")
    print(f"Total markdown chunks across priority files: {len(all_chunks)}")
    print(f"Parsed JSONs saved to: {parsed_dir}")

if __name__ == "__main__":
    asyncio.run(run_ingestion())
