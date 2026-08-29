import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Ensure python can find our src modules
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(project_root))

from llama_parse import LlamaParse

# Load environment variables (API Key)
load_dotenv()

def test_llamaparse():
    pdf_path = project_root / "codes" / "IS456-2000(Reaffirmed2021).pdf"
    
    print(f"Starting LlamaParse on {pdf_path.name}...")
    print("This may take 1-2 minutes as it processes the document visually...")
    
    # Initialize parser
    parser = LlamaParse(
        result_type="markdown",
        parsing_instruction=(
            "This is an Indian Standard engineering code. "
            "Extract text carefully. Keep all clauses clearly headed. "
            "Extract mathematical formulas exactly as they appear. "
            "Format tables as clean markdown tables. "
            "Ignore and remove watermarks like 'SUPPLIED BY BOOK SUPPLY BUREAU'."
        )
    )
    
    # Process
    documents = parser.load_data(str(pdf_path))
    
    if not documents:
        print("Failed to extract any documents.")
        return
        
    full_markdown = "\n".join([doc.text for doc in documents])
    
    # Save the output so we can inspect it
    output_path = project_root / "data" / "parsed" / "IS456_llamaparse_raw.md"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(full_markdown)
        
    print(f"\nSuccess! Extracted {len(full_markdown)} characters of clean markdown.")
    print(f"Saved raw markdown to: {output_path}")
    
    # Print a snippet of Clause 26.2.1 to show the difference
    print("\n--- Snippet Search (Clause 26.2.1) ---")
    
    # Simple search to find the clause and print the next 500 characters
    search_str = "26.2.1"
    idx = full_markdown.find(search_str)
    if idx != -1:
        print(full_markdown[idx:idx+800])
    else:
        print("Could not easily find '26.2.1' in the text.")

if __name__ == "__main__":
    test_llamaparse()
