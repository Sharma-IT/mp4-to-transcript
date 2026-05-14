from pathlib import Path
from mp4_transcriber.auditor import find_discrepancies, get_stems_from_directory

# Requirement: Identify missing and extra transcripts based on mp4 and txt file stems
# Case: happy-path
# Invariant: Missing are in mp4 but not txt, extra are in txt but not mp4, both sorted
def test_find_discrepancies_happy_path():
    # Arrange
    mp4_stems = {"video1", "video2", "video3"}
    txt_stems = {"video2", "video3", "video4"}
    
    # Act
    missing, extra = find_discrepancies(mp4_stems, txt_stems)
    
    # Assert
    assert missing == ["video1"]
    assert extra == ["video4"]

# Requirement: Handle empty sets correctly
# Case: boundary
# Invariant: Empty inputs yield empty outputs
def test_find_discrepancies_empty():
    # Arrange
    mp4_stems = set()
    txt_stems = set()
    
    # Act
    missing, extra = find_discrepancies(mp4_stems, txt_stems)
    
    # Assert
    assert missing == []
    assert extra == []

# Requirement: Identify extra transcripts when no mp4s exist
# Case: boundary
# Invariant: All txt stems are marked as extra
def test_find_discrepancies_only_extra():
    # Arrange
    mp4_stems = set()
    txt_stems = {"video1"}
    
    # Act
    missing, extra = find_discrepancies(mp4_stems, txt_stems)
    
    # Assert
    assert missing == []
    assert extra == ["video1"]

# Requirement: Parse directories and return stems
# Case: happy-path
# Invariant: Returns unique stems without extensions, ignoring case of extensions if specified
def test_get_stems_from_directory(mocker):
    # Arrange
    mock_dir = mocker.MagicMock(spec=Path)
    
    # We want glob to return some paths based on the extension
    def mock_glob(pattern):
        if pattern == "*.mp4":
            return [Path("video1.mp4"), Path("video2.mp4")]
        elif pattern == "*.MP4":
            return [Path("video3.MP4")]
        elif pattern == "*.txt":
            return [Path("video2.txt")]
        return []
        
    mock_dir.glob.side_effect = mock_glob
    
    # Act
    mp4_stems = get_stems_from_directory(mock_dir, ["*.mp4", "*.MP4"])
    txt_stems = get_stems_from_directory(mock_dir, ["*.txt"])
    
    # Assert
    assert mp4_stems == {"video1", "video2", "video3"}
    assert txt_stems == {"video2"}

