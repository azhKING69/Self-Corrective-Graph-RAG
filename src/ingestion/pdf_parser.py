import os
import fitz  # PyMuPDF
from pathlib import Path

def parse_pdf(file_path):
    """
    Extracts text from a given PDF file using PyMuPDF.
    """
    print(f"Parsing: {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
        
    doc = fitz.open(file_path)
    full_text = ""
    
    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text = page.get_text("text")
        full_text += f"\n--- Page {page_num + 1} ---\n{text}"
        
    return full_text

if __name__ == "__main__":
    # Test on IS 456
    project_dir = Path(__file__).resolve().parent.parent.parent
    pdf_path = project_dir / "codes" / "IS456-2000(Reaffirmed2021).pdf"
    
    try:
        text = parse_pdf(pdf_path)
        print(f"Successfully extracted {len(text)} characters.")
        print("First 500 characters:")
        print(text[:500])
    except Exception as e:
        print(f"Error parsing PDF: {e}")
