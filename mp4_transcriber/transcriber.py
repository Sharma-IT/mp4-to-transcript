from pathlib import Path
from typing import List

def build_whisper_cmd(mp4_path: Path, out_dir: Path) -> List[str]:
    """
    Builds the command line arguments for running whisper.
    
    Args:
        mp4_path: Path to the input video file.
        out_dir: Path to the output directory for transcripts.
        
    Returns:
        A list of strings representing the command line arguments.
    """
    return [
        "whisper",
        str(mp4_path),
        "--model", "tiny",
        "--output_format", "txt",
        "--output_dir", str(out_dir),
        "--verbose", "False",
    ]

def needs_transcription(txt_path: Path) -> bool:
    """
    Determines whether a video needs to be transcribed based on its transcript file.
    
    Args:
        txt_path: Path to the expected transcript text file.
        
    Returns:
        True if the transcript is missing or empty, False otherwise.
    """
    if txt_path.exists() and txt_path.stat().st_size > 0:
        return False
    return True
