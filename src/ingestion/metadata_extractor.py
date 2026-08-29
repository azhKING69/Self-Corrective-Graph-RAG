import re
from pathlib import Path

def extract_metadata_from_filename(filename: str) -> dict:
    """
    Extracts structured metadata from standard IS Code filenames.
    Example: IS456-2000(Reaffirmed2021).pdf
    """
    metadata = {
        "source_code": "",
        "part": "",
        "edition_year": "",
        "reaffirmed_year": "",
        "domain": "general"
    }
    
    # Clean up extension
    name = filename.replace(".pdf", "")
    
    # Domain Mapping
    domain_map = {
        "456": "concrete",
        "1343": "concrete",
        "800": "steel",
        "816": "steel",
        "875": "loads",
        "1893": "earthquake"
    }
    
    # Regex to extract IS Code, Part (if any), Edition Year, Reaffirmed Year
    # Pattern handles: IS456-2000(Reaffirmed2021) and IS875-Part1-1987(Reaffirmed2018)
    pattern = r"IS(\d+)(?:-Part(\d+))?-(\d+)(?:\(Reaffirmed(\d+)\))?"
    match = re.search(pattern, name)
    
    if match:
        code_num = match.group(1)
        part_num = match.group(2)
        edition = match.group(3)
        reaffirmed = match.group(4)
        
        metadata["source_code"] = f"IS {code_num}"
        if part_num:
            metadata["source_code"] += f" Part {part_num}"
            metadata["part"] = part_num
            
        metadata["edition_year"] = edition
        metadata["reaffirmed_year"] = reaffirmed if reaffirmed else edition
        
        # Assign domain
        if code_num in domain_map:
            metadata["domain"] = domain_map[code_num]
            
    return metadata

if __name__ == "__main__":
    # Test
    print(extract_metadata_from_filename("IS875-Part1-1987(Reaffirmed2018).pdf"))
    print(extract_metadata_from_filename("IS456-2000(Reaffirmed2021).pdf"))
