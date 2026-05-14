from pathlib import Path
from mp4_transcriber.transcriber import build_whisper_cmd, needs_transcription

# Requirement: Build the whisper command line arguments correctly
# Case: happy-path
# Invariant: The returned list includes the path to the mp4, out dir, and fixed parameters
def test_build_whisper_cmd():
    # Arrange
    mp4_path = Path("/input/video.mp4")
    out_dir = Path("/output/transcripts")
    
    # Act
    cmd = build_whisper_cmd(mp4_path, out_dir)
    
    # Assert
    expected = [
        "whisper",
        "/input/video.mp4",
        "--model", "tiny",
        "--output_format", "txt",
        "--output_dir", "/output/transcripts",
        "--verbose", "False",
    ]
    assert cmd == expected

# Requirement: needs_transcription identifies files that are too small
# Case: boundary
# Invariant: returns False if file size > 0 (even if it is 1)
def test_needs_transcription_size_1(tmp_path):
    # Arrange
    txt_path = tmp_path / "test.txt"
    txt_path.write_text("a") # Size 1
    
    # Act & Assert
    assert needs_transcription(txt_path) is False

# Requirement: Determine if transcription is needed when transcript exists and is not empty
# Case: happy-path
# Invariant: Returns False when file exists and size > 0
def test_needs_transcription_false_when_exists(mocker):
    # Arrange
    txt_path = mocker.MagicMock(spec=Path)
    txt_path.exists.return_value = True
    txt_path.stat.return_value.st_size = 100
    
    # Act
    result = needs_transcription(txt_path)
    
    # Assert
    assert result is False

# Requirement: Determine if transcription is needed when transcript does not exist
# Case: happy-path
# Invariant: Returns True when file does not exist
def test_needs_transcription_true_when_missing(mocker):
    # Arrange
    txt_path = mocker.MagicMock(spec=Path)
    txt_path.exists.return_value = False
    
    # Act
    result = needs_transcription(txt_path)
    
    # Assert
    assert result is True

# Requirement: Determine if transcription is needed when transcript exists but is empty
# Case: boundary
# Invariant: Returns True when file exists but size == 0
def test_needs_transcription_true_when_empty(mocker):
    # Arrange
    txt_path = mocker.MagicMock(spec=Path)
    txt_path.exists.return_value = True
    txt_path.stat.return_value.st_size = 0
    
    # Act
    result = needs_transcription(txt_path)
    
    # Assert
    assert result is True
