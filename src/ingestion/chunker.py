import re

def chunk_markdown_by_clause(markdown_text: str, base_metadata: dict) -> list[dict]:
    """
    Splits LlamaParse markdown text into chunks based on Markdown headers.
    Catches formats like:
    '## 26.2.1 Development Length'
    '### Table 65'
    """
    chunks = []
    lines = markdown_text.split('\n')
    
    current_chunk = None
    current_text = []
    
    # Regex to match markdown headers containing a clause number or table
    header_pattern = re.compile(r'^(#{1,6})\s+(?:Clause\s+)?(\d+\.\d+(?:\.\d+)*)\s*(.*)', re.IGNORECASE)
    table_pattern = re.compile(r'^(#{1,6})\s+(Table\s+[\d\w]+)\s*(.*)', re.IGNORECASE)
    
    for line in lines:
        clause_match = header_pattern.match(line)
        table_match = table_pattern.match(line)
        
        if clause_match or table_match:
            # Save previous chunk
            if current_chunk:
                current_chunk["text"] = "\n".join(current_text).strip()
                if current_chunk["text"]:
                    chunks.append(current_chunk)
                
            current_text = [line]
            current_chunk = base_metadata.copy()
            
            if clause_match:
                current_chunk["content_type"] = "clause"
                current_chunk["clause_number"] = clause_match.group(2)
                current_chunk["clause_title"] = clause_match.group(3).strip()
            else:
                current_chunk["content_type"] = "table"
                current_chunk["table_number"] = table_match.group(2).title()
                current_chunk["table_title"] = table_match.group(3).strip()
        else:
            if current_chunk:
                current_text.append(line)
            else:
                # Preamble before any major clauses
                current_chunk = base_metadata.copy()
                current_chunk["content_type"] = "preamble"
                current_text = [line]
                
    if current_chunk:
        current_chunk["text"] = "\n".join(current_text).strip()
        if current_chunk["text"]:
            chunks.append(current_chunk)
        
    return chunks
