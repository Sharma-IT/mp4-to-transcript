import argparse
import sys
import logging
import subprocess
from pathlib import Path
from typing import List, Optional

from mp4_transcriber.auditor import find_discrepancies, get_stems_from_directory
from mp4_transcriber.combiner import format_combined_transcript
from mp4_transcriber.transcriber import (
    DEFAULT_MODEL,
    DEFAULT_MODEL_DIR,
    build_ffmpeg_cmd,
    build_whisper_cmd,
    ensure_model,
    needs_transcription,
)

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

def handle_audit(base_dir: Path) -> None:
    mp4_stems = get_stems_from_directory(base_dir, ["*.mp4", "*.MP4"])
    out_dir = base_dir / "transcripts"
    txt_stems = get_stems_from_directory(out_dir, ["*.txt"]) if out_dir.exists() else set()
    
    missing, extra = find_discrepancies(mp4_stems, txt_stems)
    
    logger.info(f"mp4={len(mp4_stems)} txt={len(txt_stems)} missing={len(missing)} extra={len(extra)}")
    if missing:
        logger.info(f"FIRST_MISSING {missing[:5]}")
    if extra:
        logger.info(f"FIRST_EXTRA {extra[:5]}")

def handle_combine(base_dir: Path, out_file: Path) -> None:
    source_dir = base_dir / "transcripts"
    if not source_dir.exists():
        logger.info("combined=0 output=NONE")
        return
        
    txt_files = sorted(p for p in source_dir.glob("*.txt") if p.is_file())
    if not txt_files:
        logger.info("combined=0 output=NONE")
        return
        
    files_data = []
    for txt_path in txt_files:
        content = txt_path.read_text(encoding="utf-8", errors="replace")
        files_data.append((txt_path.name, content))
        
    combined_content = format_combined_transcript(files_data)
    out_file.write_text(combined_content, encoding="utf-8")
    logger.info(f"combined={len(files_data)} output={out_file}")

def _run(cmd: List[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def handle_transcribe(
    base_dir: Path,
    model: str = DEFAULT_MODEL,
    model_dir: Path = DEFAULT_MODEL_DIR,
    language: str = "auto",
) -> None:
    out_dir = base_dir / "transcripts"
    out_dir.mkdir(exist_ok=True)

    model_path = ensure_model(model, model_dir)

    mp4_files = sorted(list(base_dir.glob("*.mp4")) + list(base_dir.glob("*.MP4")))
    total = len(mp4_files)
    ok = 0
    skipped = 0
    failed = []

    for idx, mp4_path in enumerate(mp4_files, 1):
        txt_path = out_dir / f"{mp4_path.stem}.txt"

        if not needs_transcription(txt_path):
            skipped += 1
            logger.info(f"[{idx}/{total}] skip {mp4_path.name}")
            continue

        logger.info(f"[{idx}/{total}] transcribe {mp4_path.name}")
        wav_path = out_dir / f"{mp4_path.stem}.wav"

        try:
            extract = _run(build_ffmpeg_cmd(mp4_path, wav_path))
            if extract.returncode != 0:
                failed.append((str(mp4_path), extract.returncode))
                logger.info(f"FAILED {mp4_path.name} ffmpeg rc={extract.returncode}")
                if extract.stdout:
                    logger.info(extract.stdout[-500:])
                continue

            out_base = out_dir / mp4_path.stem
            proc = _run(build_whisper_cmd(wav_path, out_base, model_path, language))
        finally:
            wav_path.unlink(missing_ok=True)

        # If whisper succeeded and the file is now present and non-empty
        if proc.returncode == 0 and not needs_transcription(txt_path):
            ok += 1
        else:
            failed.append((str(mp4_path), proc.returncode))
            logger.info(f"FAILED {mp4_path.name} rc={proc.returncode}")
            if proc.stdout:
                logger.info(proc.stdout[-500:])

    logger.info(f"SUMMARY total={total} new_success={ok} skipped_existing={skipped} failed={len(failed)}")

    if failed:
        fail_log = out_dir / "_transcription_failures.log"
        lines = [f"{rc}\t{path}\n" for path, rc in failed]
        fail_log.write_text("".join(lines), encoding="utf-8")
        logger.info(f"Failure log: {fail_log}")

def main(args: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="CLI tool to orchestrate mp4 transcription.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    
    audit_parser = subparsers.add_parser("audit", help="Audit transcripts against mp4 files")
    audit_parser.add_argument("--dir", required=True, type=Path, help="Base directory containing mp4 files")
    
    combine_parser = subparsers.add_parser("combine", help="Combine transcripts into a single file")
    combine_parser.add_argument("--dir", required=True, type=Path, help="Base directory containing transcripts folder")
    combine_parser.add_argument("--out", required=True, type=Path, help="Output file path")
    
    transcribe_parser = subparsers.add_parser("transcribe", help="Transcribe mp4 files using whisper.cpp")
    transcribe_parser.add_argument("--dir", required=True, type=Path, help="Base directory containing mp4 files")
    transcribe_parser.add_argument("--model", default=DEFAULT_MODEL, help=f"whisper.cpp ggml model (default: {DEFAULT_MODEL})")
    transcribe_parser.add_argument("--model-dir", default=DEFAULT_MODEL_DIR, type=Path, help="Directory for ggml model files")
    transcribe_parser.add_argument("--language", default="auto", help="Language code, or 'auto' to detect (default: auto)")

    parsed_args = parser.parse_args(args)

    if parsed_args.command == "audit":
        handle_audit(parsed_args.dir)
    elif parsed_args.command == "combine":
        handle_combine(parsed_args.dir, parsed_args.out)
    elif parsed_args.command == "transcribe":
        handle_transcribe(parsed_args.dir, parsed_args.model, parsed_args.model_dir, parsed_args.language)

if __name__ == "__main__":
    main(sys.argv[1:])
