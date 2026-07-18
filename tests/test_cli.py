import logging
from pathlib import Path

import pytest

from mp4_transcriber.cli import handle_transcribe, main


def _whisper_cmd(mock_run):
    """Return the whisper-cli command list from the recorded subprocess calls."""
    for call in mock_run.call_args_list:
        cmd = call.args[0]
        if cmd[0] == "whisper-cli":
            return cmd
    raise AssertionError("whisper-cli was not invoked")


def _make_pipeline(mocker, *, ffmpeg_rc=0, whisper_rc=0, produce_txt=True):
    """Mock ensure_model and subprocess.run for a whisper.cpp pipeline.

    ffmpeg calls create the target WAV; whisper-cli calls create the target
    transcript (unless produce_txt is False). Return codes are configurable so
    tests can exercise the failure branches.
    """
    mocker.patch("mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin"))

    def side_effect(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            wav = Path(cmd[-1])
            if ffmpeg_rc == 0:
                wav.write_bytes(b"RIFFfakewav")
            return mocker.MagicMock(returncode=ffmpeg_rc, stdout="ffmpeg output")
        if cmd[0] == "whisper-cli":
            out_base = Path(cmd[cmd.index("-of") + 1])
            if whisper_rc == 0 and produce_txt:
                out_base.with_suffix(".txt").write_text("new transcript")
            return mocker.MagicMock(returncode=whisper_rc, stdout="whisper output")
        raise AssertionError(f"unexpected command {cmd!r}")

    return mocker.patch("subprocess.run", side_effect=side_effect)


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
    assert "�" in content


# Requirement: CLI can route to the transcribe command and orchestrate the pipeline
# Case: happy-path
# Invariant: ffmpeg extracts audio and whisper-cli produces the transcript
def test_cli_transcribe_command(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mock_run = _make_pipeline(mocker)

    caplog.set_level(logging.INFO)
    args = ["transcribe", "--dir", str(base_dir)]

    # Act
    main(args)

    # Assert
    assert (base_dir / "transcripts" / "video1.txt").exists()
    assert "new_success=1" in caplog.text
    invoked = [call.args[0][0] for call in mock_run.call_args_list]
    assert invoked == ["ffmpeg", "whisper-cli"]


# Requirement: Transcribe removes the intermediate WAV after each file
# Case: boundary
# Invariant: No .wav artefacts are left in the transcripts directory
def test_cli_transcribe_cleans_up_wav(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    _make_pipeline(mocker)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert list((base_dir / "transcripts").glob("*.wav")) == []


# Requirement: The transcribe command resolves the model before running the batch
# Case: happy-path
# Invariant: ensure_model is consulted exactly once for the batch
def test_cli_transcribe_resolves_model_once(tmp_path, mocker):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    (base_dir / "video2.mp4").write_text("video")
    ensure = mocker.patch(
        "mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin")
    )

    def side_effect(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"wav")
        else:
            Path(cmd[cmd.index("-of") + 1]).with_suffix(".txt").write_text("t")
        return mocker.MagicMock(returncode=0, stdout="")

    mocker.patch("subprocess.run", side_effect=side_effect)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    ensure.assert_called_once()


# Requirement: A custom model is threaded through to model resolution
# Case: boundary
# Invariant: --model overrides the default and reaches ensure_model
def test_cli_transcribe_custom_model(tmp_path, mocker):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    ensure = mocker.patch(
        "mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-small.bin")
    )

    def side_effect(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"wav")
        else:
            Path(cmd[cmd.index("-of") + 1]).with_suffix(".txt").write_text("t")
        return mocker.MagicMock(returncode=0, stdout="")

    mocker.patch("subprocess.run", side_effect=side_effect)

    # Act
    main(["transcribe", "--dir", str(base_dir), "--model", "small"])

    # Assert
    assert ensure.call_args.args[0] == "small"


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
# Invariant: summary shows skipped count and the pipeline is not run
def test_cli_transcribe_skipping(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "video1.txt").write_text("already here")

    mocker.patch("mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin"))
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
    (transcripts_dir / "video1.txt").write_text("")  # Empty

    _make_pipeline(mocker)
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


# Requirement: Handle transcribe when whisper fails
# Case: error
# Invariant: failed count is incremented and a failure log is written
def test_cli_transcribe_failure(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    _make_pipeline(mocker, whisper_rc=1, produce_txt=False)

    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "failed=1" in caplog.text
    fail_log = base_dir / "transcripts" / "_transcription_failures.log"
    assert fail_log.exists()
    log_body = fail_log.read_text()
    assert "video1.mp4" in log_body  # the offending path is recorded
    assert "\t" in log_body  # tab-separated "<rc>\t<path>" line


# Requirement: Handle transcribe when ffmpeg fails to extract audio
# Case: error-boundary
# Invariant: whisper is not run and the file is marked failed
def test_cli_transcribe_ffmpeg_failure(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mock_run = _make_pipeline(mocker, ffmpeg_rc=1)

    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "failed=1" in caplog.text
    invoked = [call.args[0][0] for call in mock_run.call_args_list]
    assert invoked == ["ffmpeg"]  # whisper never runs after ffmpeg fails


# Requirement: Transcribe handles case where whisper returns 0 but no file created
# Case: error-boundary
# Invariant: failed count is incremented
def test_cli_transcribe_no_file_produced(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    _make_pipeline(mocker, produce_txt=False)

    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "failed=1" in caplog.text


# Requirement: Uppercase .MP4 files are discovered and transcribed
# Case: boundary
# Invariant: The upstream glob covers both *.mp4 and *.MP4
def test_cli_transcribe_finds_uppercase_mp4(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "clip.MP4").write_text("video")
    _make_pipeline(mocker)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert (base_dir / "transcripts" / "clip.txt").exists()
    assert "new_success=1" in caplog.text


# Requirement: Progress is reported with a 1-based index and the true total
# Case: happy-path
# Invariant: The first of one file logs [1/1] and the summary reports total=1
def test_cli_transcribe_reports_index_and_total(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    _make_pipeline(mocker)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "[1/1] transcribe video1.mp4" in caplog.text
    assert "SUMMARY total=1" in caplog.text


# Requirement: Successful transcriptions accumulate across the batch
# Case: boundary
# Invariant: Two successes report new_success=2, not 1
def test_cli_transcribe_counts_multiple_successes(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    (base_dir / "video2.mp4").write_text("video")
    _make_pipeline(mocker)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "new_success=2" in caplog.text


# Requirement: Skipped files accumulate across the batch
# Case: boundary
# Invariant: Two existing transcripts report skipped_existing=2, not 1
def test_cli_transcribe_counts_multiple_skips(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    (base_dir / "video2.mp4").write_text("video")
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "video1.txt").write_text("done")
    (transcripts_dir / "video2.txt").write_text("done")
    mocker.patch("mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin"))
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "skipped_existing=2" in caplog.text


# Requirement: A skipped file does not halt processing of later files
# Case: boundary
# Invariant: After skipping the first file, the second is still transcribed
def test_cli_transcribe_skip_does_not_halt_batch(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "a_done.mp4").write_text("video")
    (base_dir / "b_new.mp4").write_text("video")
    transcripts_dir = base_dir / "transcripts"
    transcripts_dir.mkdir()
    (transcripts_dir / "a_done.txt").write_text("already here")
    _make_pipeline(mocker)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert (transcripts_dir / "b_new.txt").exists()
    assert "new_success=1" in caplog.text
    assert "skipped_existing=1" in caplog.text


# Requirement: A file that fails audio extraction does not halt the batch
# Case: error-boundary
# Invariant: After ffmpeg fails on the first file, the second is still transcribed
def test_cli_transcribe_continues_after_ffmpeg_failure(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "a_fail.mp4").write_text("video")
    (base_dir / "b_ok.mp4").write_text("video")
    mocker.patch("mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin"))

    def side_effect(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            wav = Path(cmd[-1])
            if "a_fail" in wav.name:
                return mocker.MagicMock(returncode=1, stdout="ffmpeg boom")
            wav.write_bytes(b"wav")
            return mocker.MagicMock(returncode=0, stdout="")
        Path(cmd[cmd.index("-of") + 1]).with_suffix(".txt").write_text("t")
        return mocker.MagicMock(returncode=0, stdout="")

    mocker.patch("subprocess.run", side_effect=side_effect)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert (base_dir / "transcripts" / "b_ok.txt").exists()
    assert "new_success=1" in caplog.text
    assert "failed=1" in caplog.text
    assert "ffmpeg boom" in caplog.text  # extraction stdout is surfaced for diagnosis


# Requirement: Failure logs capture the subprocess output for diagnosis
# Case: error
# Invariant: The whisper stdout tail is surfaced when a transcription fails
def test_cli_transcribe_logs_failure_output(tmp_path, mocker, caplog):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mocker.patch("mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin"))

    def side_effect(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"wav")
            return mocker.MagicMock(returncode=0, stdout="")
        return mocker.MagicMock(returncode=2, stdout="whisper exploded loudly")

    mocker.patch("subprocess.run", side_effect=side_effect)
    caplog.set_level(logging.INFO)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert "whisper exploded loudly" in caplog.text


# Requirement: Subprocesses are run in text mode so their output is decoded to str
# Case: happy-path
# Invariant: Every subprocess invocation passes text=True
def test_cli_transcribe_runs_subprocess_in_text_mode(tmp_path, mocker):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mock_run = _make_pipeline(mocker)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    assert mock_run.call_args_list
    for call in mock_run.call_args_list:
        assert call.kwargs.get("text") is True


# Requirement: The default transcription language is auto-detect
# Case: happy-path
# Invariant: With no --language flag, whisper-cli receives -l auto
def test_cli_transcribe_default_language_auto(tmp_path, mocker):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mock_run = _make_pipeline(mocker)

    # Act
    main(["transcribe", "--dir", str(base_dir)])

    # Assert
    cmd = _whisper_cmd(mock_run)
    assert cmd[cmd.index("-l") + 1] == "auto"


# Requirement: A supplied --language overrides the auto default
# Case: boundary
# Invariant: --language en reaches whisper-cli as -l en
def test_cli_transcribe_language_override(tmp_path, mocker):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mock_run = _make_pipeline(mocker)

    # Act
    main(["transcribe", "--dir", str(base_dir), "--language", "en"])

    # Assert
    cmd = _whisper_cmd(mock_run)
    assert cmd[cmd.index("-l") + 1] == "en"


# Requirement: handle_transcribe defaults the language to auto when called directly
# Case: happy-path
# Invariant: The function-level default language is "auto"
def test_handle_transcribe_default_language(tmp_path, mocker):
    # Arrange
    base_dir = tmp_path / "project"
    base_dir.mkdir()
    (base_dir / "video1.mp4").write_text("video")
    mocker.patch("mp4_transcriber.cli.ensure_model", return_value=Path("/models/ggml-x.bin"))

    def side_effect(cmd, **kwargs):
        if cmd[0] == "ffmpeg":
            Path(cmd[-1]).write_bytes(b"wav")
        else:
            Path(cmd[cmd.index("-of") + 1]).with_suffix(".txt").write_text("t")
        return mocker.MagicMock(returncode=0, stdout="")

    mock_run = mocker.patch("subprocess.run", side_effect=side_effect)

    # Act
    handle_transcribe(base_dir)

    # Assert
    cmd = _whisper_cmd(mock_run)
    assert cmd[cmd.index("-l") + 1] == "auto"
