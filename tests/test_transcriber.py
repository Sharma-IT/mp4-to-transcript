from pathlib import Path

from mp4_transcriber.transcriber import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_DIR,
    build_ffmpeg_cmd,
    build_whisper_cmd,
    ensure_model,
    model_download_url,
    model_path_for,
    needs_transcription,
)

# Requirement: Build the ffmpeg command that extracts 16 kHz mono PCM audio
# Case: happy-path
# Invariant: whisper.cpp requires 16 kHz mono WAV, so the command must force -ar 16000 -ac 1
def test_build_ffmpeg_cmd_extracts_16khz_mono_wav():
    # Arrange
    input_path = Path("/input/video.mp4")
    wav_path = Path("/tmp/video.wav")

    # Act
    cmd = build_ffmpeg_cmd(input_path, wav_path)

    # Assert
    expected = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", "/input/video.mp4",
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        "/tmp/video.wav",
    ]
    assert cmd == expected


# Requirement: Build the whisper.cpp command that transcribes a WAV to a plain-text file
# Case: happy-path
# Invariant: Uses whisper-cli with the model path, no-timestamp plain text, and -of output base
def test_build_whisper_cmd_uses_whisper_cli_and_model():
    # Arrange
    wav_path = Path("/tmp/video.wav")
    out_base = Path("/output/transcripts/video")
    model_path = Path("/models/ggml-large-v3-turbo.bin")

    # Act
    cmd = build_whisper_cmd(wav_path, out_base, model_path)

    # Assert
    expected = [
        "whisper-cli",
        "-m", "/models/ggml-large-v3-turbo.bin",
        "-l", "auto",
        "-nt",
        "-otxt",
        "-of", "/output/transcripts/video",
        "-f", "/tmp/video.wav",
    ]
    assert cmd == expected


# Requirement: The transcription language is configurable
# Case: boundary
# Invariant: A supplied language code replaces the default "auto"
def test_build_whisper_cmd_honours_language():
    # Arrange
    wav_path = Path("/tmp/a.wav")
    out_base = Path("/out/a")
    model_path = Path("/models/ggml-small.bin")

    # Act
    cmd = build_whisper_cmd(wav_path, out_base, model_path, language="en")

    # Assert
    assert "-l" in cmd
    assert cmd[cmd.index("-l") + 1] == "en"


# Requirement: Resolve the on-disk path of a ggml model within a models directory
# Case: happy-path
# Invariant: The filename is ggml-<model>.bin inside the given directory
def test_model_path_for_builds_ggml_filename():
    # Arrange
    model_dir = Path("/models")

    # Act
    path = model_path_for("large-v3-turbo", model_dir)

    # Assert
    assert path == Path("/models/ggml-large-v3-turbo.bin")


# Requirement: Build the Hugging Face download URL for a ggml model
# Case: happy-path
# Invariant: URL points at the whisper.cpp repo and the ggml-<model>.bin asset
def test_model_download_url_targets_huggingface_asset():
    # Act
    url = model_download_url("base.en")

    # Assert
    assert url == (
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.en.bin"
    )


# Requirement: The default model is the high-accuracy turbo model, not tiny
# Case: happy-path
# Invariant: Quality default must be large-v3-turbo
def test_default_model_is_large_v3_turbo():
    # Assert
    assert DEFAULT_MODEL == "large-v3-turbo"


# Requirement: Models default to the shared whisper.cpp cache under the home directory
# Case: happy-path
# Invariant: The default directory is ~/.local/share/whisper-cpp/models
def test_default_model_dir_is_local_share_cache():
    # Assert
    assert DEFAULT_MODEL_DIR == (
        Path.home() / ".local" / "share" / "whisper-cpp" / "models"
    )


# Requirement: A one-byte model file is considered present, not re-downloaded
# Case: boundary
# Invariant: Any existing non-empty model (size >= 1) short-circuits the download
def test_ensure_model_accepts_one_byte_model(tmp_path, mocker):
    # Arrange
    (tmp_path / "ggml-tiny.bin").write_bytes(b"x")  # exactly 1 byte
    spy = mocker.patch("mp4_transcriber.transcriber.urlretrieve")

    # Act
    path = ensure_model("tiny", tmp_path)

    # Assert
    assert path == tmp_path / "ggml-tiny.bin"
    spy.assert_not_called()


# Requirement: A missing model directory (including parents) is created before download
# Case: boundary
# Invariant: Nested model directories are created rather than raising FileNotFoundError
def test_ensure_model_creates_nested_directory(tmp_path, mocker):
    # Arrange
    model_dir = tmp_path / "cache" / "whisper" / "models"  # parents do not exist yet
    expected = model_dir / "ggml-small.bin"

    def fake_download(url, dest):
        Path(dest).write_bytes(b"weights")

    spy = mocker.patch(
        "mp4_transcriber.transcriber.urlretrieve", side_effect=fake_download
    )

    # Act
    path = ensure_model("small", model_dir)

    # Assert
    assert path == expected
    assert expected.exists()
    spy.assert_called_once()


# Requirement: ensure_model returns an already-present model without downloading
# Case: happy-path
# Invariant: A non-empty existing model file short-circuits any network access
def test_ensure_model_uses_existing_file(tmp_path, mocker):
    # Arrange
    model_dir = tmp_path
    (model_dir / "ggml-tiny.bin").write_bytes(b"weights")
    spy = mocker.patch("mp4_transcriber.transcriber.urlretrieve")

    # Act
    path = ensure_model("tiny", model_dir)

    # Assert
    assert path == model_dir / "ggml-tiny.bin"
    spy.assert_not_called()


# Requirement: ensure_model downloads a missing model to the models directory
# Case: happy-path
# Invariant: A missing model triggers exactly one download from its Hugging Face URL
def test_ensure_model_downloads_when_missing(tmp_path, mocker):
    # Arrange
    model_dir = tmp_path / "models"
    expected = model_dir / "ggml-small.bin"

    def fake_download(url, dest):
        Path(dest).write_bytes(b"downloaded weights")

    spy = mocker.patch(
        "mp4_transcriber.transcriber.urlretrieve", side_effect=fake_download
    )

    # Act
    path = ensure_model("small", model_dir)

    # Assert
    assert path == expected
    assert expected.exists()
    assert expected.stat().st_size > 0
    spy.assert_called_once()
    assert spy.call_args.args[0] == model_download_url("small")


# Requirement: A zero-byte model on disk is treated as absent and re-downloaded
# Case: boundary
# Invariant: An empty model file must not be trusted; it triggers a fresh download
def test_ensure_model_redownloads_empty_file(tmp_path, mocker):
    # Arrange
    model_dir = tmp_path
    stale = model_dir / "ggml-tiny.bin"
    stale.write_bytes(b"")

    def fake_download(url, dest):
        Path(dest).write_bytes(b"fresh weights")

    spy = mocker.patch(
        "mp4_transcriber.transcriber.urlretrieve", side_effect=fake_download
    )

    # Act
    path = ensure_model("tiny", model_dir)

    # Assert
    assert path == stale
    assert stale.stat().st_size > 0
    spy.assert_called_once()


# Requirement: needs_transcription identifies files that are too small
# Case: boundary
# Invariant: returns False if file size > 0 (even if it is 1)
def test_needs_transcription_size_1(tmp_path):
    # Arrange
    txt_path = tmp_path / "test.txt"
    txt_path.write_text("a")  # Size 1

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
