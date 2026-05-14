from mp4_transcriber.combiner import format_combined_transcript

# Requirement: Format multiple transcripts into a single string with headers
# Case: happy-path
# Invariant: Each transcript has a header with filename and index, separated by double newlines
def test_format_combined_transcript_happy_path():
    # Arrange
    files_data = [
        ("video1.txt", "Transcript for video 1"),
        ("video2.txt", "Transcript for video 2\nLine 2"),
    ]
    
    # Act
    result = format_combined_transcript(files_data)
    
    # Assert
    expected = (
        "===== video1.txt (1/2) =====\n"
        "Transcript for video 1\n\n"
        "===== video2.txt (2/2) =====\n"
        "Transcript for video 2\nLine 2\n\n"
    )
    assert result == expected

# Requirement: Handle trailing whitespace correctly in file contents
# Case: boundary
# Invariant: File contents should have right-whitespace stripped before formatting
def test_format_combined_transcript_strips_whitespace():
    # Arrange
    files_data = [
        ("video.txt", "Text with trailing spaces    \n\n"),
    ]
    
    # Act
    result = format_combined_transcript(files_data)
    
    # Assert
    expected = (
        "===== video.txt (1/1) =====\n"
        "Text with trailing spaces\n\n"
    )
    assert result == expected

# Requirement: Handle empty input
# Case: boundary
# Invariant: Returns an empty string
def test_format_combined_transcript_empty():
    # Arrange
    files_data = []
    
    # Act
    result = format_combined_transcript(files_data)
    
    # Assert
    assert result == ""
