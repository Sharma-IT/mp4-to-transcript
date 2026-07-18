# mp4-to-transcript

A CLI tool to orchestrate MP4 transcription with [whisper.cpp](https://github.com/ggerganov/whisper.cpp), audit transcript coverage, and combine multiple transcripts into a single document.

Transcription runs locally through `whisper-cli`, which is Metal-accelerated on Apple Silicon, using the high-accuracy `large-v3-turbo` model by default. Audio is normalised to 16 kHz mono with `ffmpeg` before transcription.

## Features

- **Audit**: Compare MP4 files against existing transcripts to identify missing or extra files.
- **Transcribe**: Batch transcribe MP4 files in a directory. Each file is decoded to 16 kHz mono audio with `ffmpeg`, then transcribed with whisper.cpp. Already-transcribed files are skipped.
- **Combine**: Merge all transcripts in a directory into a single, well-formatted text file for easy review.

## Requirements

- **ffmpeg** and **whisper.cpp** on your `PATH`. On macOS:
  ```bash
  brew install ffmpeg whisper-cpp
  ```
  (`whisper-cpp` provides the `whisper-cli` binary.) On other platforms, install ffmpeg from your package manager and build whisper.cpp so that `whisper-cli` is available.
- **Python 3.9+**.

The whisper.cpp ggml model is downloaded automatically on first use to `~/.local/share/whisper-cpp/models` and reused thereafter.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/Sharma-IT/mp4-to-transcript.git
    cd mp4-to-transcript
    ```

2.  **Set up a virtual environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install the development dependencies** (for tests and mutation testing):
    ```bash
    pip install pytest pytest-mock "mutmut<3"
    ```

## Usage

The tool provides three primary commands.

### 1. Audit Transcripts
Check which MP4 files are missing transcripts:
```bash
python -m mp4_transcriber.cli audit --dir /path/to/videos
```

### 2. Batch Transcribe
Transcribe all missing MP4 files in a directory:
```bash
python -m mp4_transcriber.cli transcribe --dir /path/to/videos
```
Transcripts are written to a `transcripts/` subdirectory. Already-transcribed files are skipped.

Options:

| Flag | Default | Description |
| --- | --- | --- |
| `--model` | `large-v3-turbo` | whisper.cpp ggml model name (e.g. `tiny.en`, `base.en`, `small`, `medium`, `large-v3`). |
| `--model-dir` | `~/.local/share/whisper-cpp/models` | Directory that holds ggml model files. |
| `--language` | `auto` | Language code, or `auto` to detect. |

```bash
# Faster, lower-accuracy English-only run
python -m mp4_transcriber.cli transcribe --dir /path/to/videos --model base.en --language en
```

### 3. Combine Transcripts
Merge all `.txt` transcripts into a single file:
```bash
python -m mp4_transcriber.cli combine --dir /path/to/videos --out combined.txt
```

## Development

### Running Tests
```bash
PYTHONPATH=. pytest tests/
```

### Mutation Testing
The project uses `mutmut` (pinned to `<3` to match the configuration in `pyproject.toml`) for mutation testing. Due to bytecode changes in newer Python versions, it is recommended to run mutation tests using Python 3.9:
```bash
source venv/bin/activate
PYTHONPATH=. mutmut run
mutmut results
```

## License
MIT
