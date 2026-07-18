from pathlib import Path
from typing import List
from urllib.request import urlretrieve

# whisper.cpp (whisper-cli) with a ggml model is the transcription engine: it is
# Metal-accelerated on Apple Silicon and, unlike the tiny OpenAI model, large-v3-turbo
# gives near-best accuracy. Audio is first normalised to 16 kHz mono PCM, which is the
# only format whisper.cpp reads.
DEFAULT_MODEL = "large-v3-turbo"
DEFAULT_MODEL_DIR = Path.home() / ".local" / "share" / "whisper-cpp" / "models"
MODEL_BASE_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main"


def build_ffmpeg_cmd(input_path: Path, wav_path: Path) -> List[str]:
    """Build the ffmpeg command that extracts 16 kHz mono PCM audio.

    Args:
        input_path: Path to the input video/audio file.
        wav_path: Path to the WAV file to produce.

    Returns:
        A list of command-line arguments for ffmpeg.
    """
    return [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(input_path),
        "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
        str(wav_path),
    ]


def build_whisper_cmd(
    wav_path: Path,
    out_base: Path,
    model_path: Path,
    language: str = "auto",
) -> List[str]:
    """Build the whisper.cpp command that writes a plain-text transcript.

    Args:
        wav_path: Path to the 16 kHz mono WAV file to transcribe.
        out_base: Output path without extension; whisper-cli appends ".txt".
        model_path: Path to the ggml model file.
        language: Language code, or "auto" to detect.

    Returns:
        A list of command-line arguments for whisper-cli.
    """
    return [
        "whisper-cli",
        "-m", str(model_path),
        "-l", language,
        "-nt",
        "-otxt",
        "-of", str(out_base),
        "-f", str(wav_path),
    ]


def model_path_for(model: str, model_dir: Path) -> Path:
    """Return the on-disk path of a ggml model within a models directory."""
    return model_dir / f"ggml-{model}.bin"


def model_download_url(model: str) -> str:
    """Return the Hugging Face download URL for a ggml model."""
    return f"{MODEL_BASE_URL}/ggml-{model}.bin"


def ensure_model(model: str, model_dir: Path) -> Path:
    """Return the local path of a ggml model, downloading it if absent.

    A zero-byte file is treated as absent so an interrupted download is not
    trusted. The download lands on a temporary path first and is only moved into
    place once complete, so a crash never leaves a half-written model behind.

    Args:
        model: Model name, e.g. "large-v3-turbo".
        model_dir: Directory that holds ggml model files.

    Returns:
        Path to the ready-to-use model file.
    """
    path = model_path_for(model, model_dir)
    if path.exists() and path.stat().st_size > 0:
        return path

    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    urlretrieve(model_download_url(model), tmp)
    tmp.replace(path)
    return path


def needs_transcription(txt_path: Path) -> bool:
    """Return True when a transcript is missing or empty, False otherwise."""
    if txt_path.exists() and txt_path.stat().st_size > 0:
        return False
    return True
