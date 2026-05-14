import pytest
import logging
from pathlib import Path
from mp4_transcriber.cli import main

# Requirement: CLI can route to the audit command and show results
# Case: happy-path
# Invariant: the output shows correct counts
def test_cli_audit_command(tmp_path, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("fake video")
    (base_dir / "video2.MP4").write_text("fake video")
    
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "video1.txt").write_text("transcript 1")
    
    caplog.set_level(logging.INFO)
    args = ["audit", "--dir", str(base_dir)]
    
    # Act
    main(args)
    
    # Assert
    assert "mp4=2 txt=1 missing=1 extra=0" in caplog.text
    assert "FIRST_MISSING ['video2']" in caplog.text

# Requirement: CLI can route to the combine command and merge files
# Case: happy-path
# Invariant: the output file contains all transcript contents
def test_cli_combine_command(tmp_path, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "video1.txt").write_text("content 1")
    (transcripts_dir / "video2.txt").write_text("content 2")
    
    out_file = tmp_path / "combined.txt"
    
    caplog.set_level(logging.INFO)
    args = ["combine", "--dir", str(base_dir), "--out", str(out_file)]
    
    # Act
    main(args)
    
    # Assert
    assert out_file.exists()
    content = out_file.read_text()
    assert "===== video1.txt" in content
    assert "content 1" in content
    assert "combined=2" in caplog.text

# Requirement: Combine handles files with invalid encoding
# Case: error-boundary
# Invariant: Does not crash, uses replacement character
def test_cli_combine_invalid_encoding(tmp_path, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    
    # Write invalid UTF-8 (e.g., a lone surrogate or a bad sequence)
    (transcripts_dir / "bad.txt").write_bytes(b"content \xff with bad byte")
    
    out_file = tmp_path / "combined.txt"
    caplog.set_level(logging.INFO)
    
    # Act
    main(["combine", "--dir", str(base_dir), "--out", str(out_file)])
    
    # Assert
    assert out_file.exists()
    assert "combined=1" in caplog.text
    # Should contain the replacement character (U+FFFD)
    content = out_file.read_text()
    assert "\ufffd" in content

# Requirement: CLI can route to the transcribe command and orchestrate whisper
# Case: happy-path
# Invariant: whisper is called for missing transcripts
def test_cli_transcribe_command(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    
    # Mock subprocess.run to simulate whisper success
    mock_run = mocker.patch("subprocess.run")
    
    def side_effect(cmd, **kwargs):
        # cmd: ['whisper', mp4_path, '--model', 'tiny', '--output_format', 'txt', '--output_dir', out_dir, '--verbose', 'False']
        # out_dir is at index 7
        out_dir = Path(cmd[7])
        # mp4_path is at index 1
        stem = Path(cmd[1]).stem
        out_dir.mkdir(exist_ok=True)
        (out_dir / f"{stem}.txt").write_text("new transcript")
        return mocker.MagicMock(returncode=0)
    
    mock_run.side_effect = side_effect
    
    caplog.set_level(logging.INFO)
    args = ["transcribe", "--dir", str(base_dir)]
    
    # Act
    main(args)
    
    # Assert
    assert (base_dir / "transcripts" / "video1.txt").exists()
    assert "new_success=1" in caplog.text

# Requirement: Missing required arguments should exit and show help
# Case: error
# Invariant: SystemExit is raised when required args are missing
def test_cli_missing_command():
    # Arrange
    args = []
    
    # Act & Assert
    with pytest.raises(SystemExit):
        main(args)

# Requirement: Handle combine when transcripts directory is missing
# Case: error-boundary
# Invariant: logs 0 combined
def test_cli_combine_missing_dir(tmp_path, caplog):
    # Arrange
    base_dir = tmp_path / "missing"
    out_file = tmp_path / "out.txt"
    caplog.set_level(logging.INFO)
    
    # Act
    main(["combine", "--dir", str(base_dir), "--out", str(out_file)])
    
    # Assert
    assert "combined=0" in caplog.text

# Requirement: Audit requires --dir argument
# Case: error
# Invariant: SystemExit raised if --dir missing
def test_cli_audit_missing_dir():
    with pytest.raises(SystemExit):
        main(["audit"])

# Requirement: Combine requires --dir and --out
# Case: error
# Invariant: SystemExit raised if args missing
def test_cli_combine_missing_args():
    with pytest.raises(SystemExit):
        main(["combine", "--dir", "/tmp"])
    with pytest.raises(SystemExit):
        main(["combine", "--out", "/tmp/out.txt"])

# Requirement: Transcribe requires --dir
# Case: error
# Invariant: SystemExit raised if --dir missing
def test_cli_transcribe_missing_dir():
    with pytest.raises(SystemExit):
        main(["transcribe"])

# Requirement: Transcribe handles skipped files correctly
# Case: happy-path
# Invariant: summary shows skipped count
def test_cli_transcribe_skipping(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "video1.txt").write_text("already here")
    
    # Mock subprocess.run to ensure it is NOT called
    mock_run = mocker.patch("subprocess.run")
    
    caplog.set_level(logging.INFO)
    
    # Act
    main(["transcribe", "--dir", str(base_dir)])
    
    # Assert
    assert "skipped_existing=1" in caplog.text
    assert "skip video1.mp4" in caplog.text
    mock_run.assert_not_called()

# Requirement: Transcribe handles existing empty transcript files
# Case: boundary
# Invariant: empty file is NOT skipped
def test_cli_transcribe_empty_file(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "video1.txt").write_text("") # Empty
    
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.returncode = 0
    
    # Side effect to create the file (simulating whisper overwriting it)
    def side_effect(cmd, **kwargs):
        Path(cmd[7]).mkdir(exist_ok=True)
        (Path(cmd[7]) / "video1.txt").write_text("fixed content")
        return mocker.MagicMock(returncode=0)
    mock_run.side_effect = side_effect
    
    caplog.set_level(logging.INFO)
    
    # Act
    main(["transcribe", "--dir", str(base_dir)])
    
    # Assert
    assert "transcribe video1.mp4" in caplog.text
    assert "new_success=1" in caplog.text

# Requirement: Audit handles empty directories
# Case: boundary
# Invariant: counts are zero
def test_cli_audit_empty(tmp_path, caplog):
    # Arrange
    base_dir = tmp_path / "empty"
    base_dir.mkdir()
    caplog.set_level(logging.INFO)
    
    # Act
    main(["audit", "--dir", str(base_dir)])
    
    # Assert
    assert "mp4=0 txt=0 missing=0 extra=0" in caplog.text

# Requirement: Handle transcribe when a transcription fails
# Case: error
# Invariant: failed count is incremented and log is created
def test_cli_transcribe_failure(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    
    mock_run = mocker.patch("subprocess.run")
    mock_run.return_value.returncode = 1
    mock_run.return_value.stdout = "Whisper Error"
    
    caplog.set_level(logging.INFO)
    
    # Act
    main(["transcribe", "--dir", str(base_dir)])
    
    # Assert
# Requirement: Transcribe handles case where whisper returns 0 but no file created
# Case: error-boundary
# Invariant: failed count is incremented
def test_cli_transcribe_no_file_produced(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    
    # Mock subprocess.run to return 0 but NOT create the file
    mocker.patch("subprocess.run").return_value.returncode = 0
    
    caplog.set_level(logging.INFO)
    
    # Act
    main(["transcribe", "--dir", str(base_dir)])
    
    # Assert
    assert "failed=1" in caplog.text
