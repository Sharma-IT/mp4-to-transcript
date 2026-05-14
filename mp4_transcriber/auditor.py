from pathlib import Path
from typing import Iterable, Tuple, List, Set

def find_discrepancies(mp4_stems: Set[str], txt_stems: Set[str]) -> Tuple[List[str], List[str]]:
    """
    Identifies missing and extra transcripts based on sets of file stems.
    
    Args:
        mp4_stems: Set of video file stems.
        txt_stems: Set of transcript file stems.
        
    Returns:
        A tuple of (missing_stems, extra_stems), both sorted.
    """
    missing = sorted(mp4_stems - txt_stems)
    extra = sorted(txt_stems - mp4_stems)
    return missing, extra

def get_stems_from_directory(directory: Path, patterns: Iterable[str]) -> Set[str]:
    """
    Extracts unique file stems from a directory matching the given glob patterns.
    
    Args:
        directory: Path to the directory.
        patterns: An iterable of glob patterns (e.g., ["*.mp4", "*.MP4"]).
        
    Returns:
        A set of file stems (filenames without extensions).
    """
    stems = set()
    for pattern in patterns:
        for filepath in directory.glob(pattern):
            stems.add(filepath.stem)
    return stems
