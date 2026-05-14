from typing import List, Tuple

def format_combined_transcript(files_data: List[Tuple[str, str]]) -> str:
    """
    Formats multiple transcript file contents into a single concatenated string.
    
    Args:
        files_data: A list of tuples containing (filename, content).
        
    Returns:
        A formatted string with headers and content.
    """
    if not files_data:
        return ""
        
    total_files = len(files_data)
    result = []
    
    for idx, (filename, content) in enumerate(files_data, 1):
        header = f"===== {filename} ({idx}/{total_files}) ====="
        text = content.rstrip()
        result.append(f"{header}\n{text}\n\n")
        
    return "".join(result)
