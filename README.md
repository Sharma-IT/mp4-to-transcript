# mp4-to-transcript

A CLI tool to orchestrate MP4 transcription using OpenAI's Whisper, audit transcript coverage, and combine multiple transcripts into a single document.

## Features

- **Audit**: Compare MP4 files against existing transcripts to identify missing or extra files.
- **Transcribe**: Batch transcribe MP4 files in a directory using the Whisper CLI.
- **Combine**: Merge all transcripts in a directory into a single, well-formatted text file for easy review.

## Installation

1.  **Clone the repository**:
    ```bash
    git clone https://github.com/shubham/mp4-to-transcript.git
    cd mp4-to-transcript
    ```

2.  **Set up a virtual environment**:
    ```bash
    python3 -m venv venv
    source venv/bin/activate
    ```

3.  **Install dependencies**:
    ```bash
    pip install pytest pytest-mock mutmut
    # Ensure whisper is installed on your system
    # pip install openai-whisper
    ```

## Usage

The tool provides three primary commands:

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
*Note: This command skips already transcribed files to save time.*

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
The project uses `mutmut` for mutation testing. Due to bytecode changes in newer Python versions, it is recommended to run mutation tests using Python 3.9:
```bash
source venv/bin/activate
PYTHONPATH=. mutmut run
mutmut results
```

## License
MIT
