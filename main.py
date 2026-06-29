#!/usr/bin/env python
"""
Video Subtitle Generator
=========================
Extract audio from video → speech-to-text via Faster-Whisper →
translate (optional, Ollama recommended) → generate SRT subtitle file.

Also supports:
  - Extracting embedded subtitle streams (text-based)
  - OCR extraction of hard-coded (burned-in) subtitles
  - Bilingual subtitle output
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

from audio_extractor import extract_audio, extract_embedded_subtitles, probe_subtitle_info
from transcriber import Transcriber
from translator import translate_segments
from subtitle_writer import write_srt, merge_segments, polish_timestamps
from diarizer import SpeakerDiarizer, split_by_speaker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate SRT subtitles from video files.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic: auto-detect → Ollama translation, outputs 3 SRT files
  python main.py video.mp4

  # English → Chinese, medium model
  python main.py video.mp4 -s en -m medium

  # Output files produced:
  #   video.src.srt   — source language (original timestamps)
  #   video.srt       — translated
  #   video.bi.srt    — bilingual

  # Extract subtitles (embedded streams → OCR fallback)
  python main.py video.mp4 --extract-sub

  # Skip translation (source only)
  python main.py video.mp4 -s zh --no-translate

  # Google Translate fallback
  python main.py video.mp4 --translator google

  # Custom Ollama model
  python main.py video.mp4 --ollama-model qwen2.5:14b
        """,
    )

    # ── Required ──────────────────────────────────────────
    parser.add_argument(
        "video", type=str,
        help="Path to the input video file.",
    )

    # ── Languages ─────────────────────────────────────────
    parser.add_argument(
        "-s", "--source-lang", type=str, default=None,
        help="Source language code (e.g. en, ja, zh). Default: auto-detect.",
    )
    parser.add_argument(
        "-t", "--target-lang", type=str, default="zh",
        help="Target language code for translation. Default: zh (Chinese).",
    )

    # ── Model ─────────────────────────────────────────────
    parser.add_argument(
        "-m", "--model", type=str, default="small",
        choices=list(Transcriber.MODELS.keys()),
        help="Faster-Whisper model size. Default: small.",
    )
    parser.add_argument(
        "--device", type=str, default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Device for Faster-Whisper. Default: auto.",
    )

    # ── Output ────────────────────────────────────────────
    parser.add_argument(
        "-o", "--output", type=str, default=None,
        help="Output SRT file path (for the translated / primary subtitle). "
             "Source and bilingual files are named from this path. "
             "Default: <video_name>.srt.",
    )

    # ── Translation backend ───────────────────────────────
    parser.add_argument(
        "--translator", type=str, default="ollama",
        choices=["ollama", "google"],
        help="Translation backend. 'ollama' (local, context-aware, recommended) "
             "or 'google' (free API, fallback). Default: ollama.",
    )
    parser.add_argument(
        "--ollama-model", type=str, default="qwen2.5:7b",
        help="Ollama model name. Default: qwen2.5:7b.",
    )
    parser.add_argument(
        "--ollama-host", type=str, default="http://localhost:11434",
        help="Ollama API host. Default: http://localhost:11434.",
    )
    parser.add_argument(
        "--no-translate", action="store_true",
        help="Skip translation entirely.",
    )

    # ── Subtitle extraction mode ──────────────────────────
    parser.add_argument(
        "--extract-sub", action="store_true",
        help="Extract subtitles instead of transcribing. "
             "Tries embedded streams first, falls back to OCR.",
    )
    parser.add_argument(
        "--sub-stream", type=int, default=None,
        help="Specific subtitle stream index to extract (0-based).",
    )
    parser.add_argument(
        "--probe-subs", action="store_true",
        help="Only probe and list subtitle streams, then exit.",
    )
    parser.add_argument(
        "--ocr-force", action="store_true",
        help="Force OCR even if embedded subtitle streams exist.",
    )
    parser.add_argument(
        "--ocr-interval", type=float, default=0.5,
        help="Frame interval for OCR in seconds (lower = more accurate but "
             "slower). Default: 0.5.",
    )

    # ── Speaker diarization ───────────────────────────────
    parser.add_argument(
        "--diarize", action="store_true",
        help="Enable speaker diarization. Identifies who spoke when, "
             "and splits subtitles at speaker change points.",
    )
    parser.add_argument(
        "--hf-token", type=str, default=None,
        help="HuggingFace token for pyannote diarization model. "
             "Can also set HF_TOKEN env variable.",
    )
    parser.add_argument(
        "--proxy", type=str, default=None,
        help="HTTP(S) proxy for model downloads. "
             "e.g. --proxy http://127.0.0.1:7890 (Clash) or "
             "--proxy http://127.0.0.1:10809 (v2ray).",
    )

    # ── Transcription tuning ──────────────────────────────
    parser.add_argument(
        "--no-merge", action="store_true",
        help="Disable merging. Keep every VAD segment as a separate subtitle "
             "(will produce very short / flickering subtitles).",
    )
    parser.add_argument(
        "--max-speech-duration", type=float, default=6.0,
        help="Max seconds of continuous speech before VAD splits. "
             "Lower = shorter subtitles. Default: 6.0.",
    )
    parser.add_argument(
        "--min-silence", type=float, default=0.3,
        help="Minimum silence (seconds) to split speech. Default: 0.3.",
    )
    parser.add_argument(
        "--no-vad", action="store_true",
        help="Disable Voice Activity Detection during transcription.",
    )
    parser.add_argument(
        "--beam-size", type=int, default=5,
        help="Beam size for transcription decoding. Default: 5.",
    )
    parser.add_argument(
        "--temp-dir", type=str, default=None,
        help="Directory for temporary files. Default: system temp.",
    )

    return parser


# ═══════════════════════════════════════════════════════════
#  Subtitle Extraction Pipeline
# ═══════════════════════════════════════════════════════════

def _run_extraction(args: argparse.Namespace, video_path: Path,
                    output_path: Path) -> Path | None:
    """
    Extract subtitles: try embedded streams first, OCR fallback.
    Returns the output path on success, None if nothing extracted.
    """
    # Probe for embedded streams
    from audio_extractor import _probe_subtitle_streams
    streams = _probe_subtitle_streams(video_path)

    has_text_streams = any(
        s.get("codec_name") != "hdmv_pgs_subtitle"
        for s in streams
    )

    extracted_path = None

    if has_text_streams and not args.ocr_force:
        print("\nEmbedded subtitle stream(s) found, extracting...")
        extracted = extract_embedded_subtitles(
            video_path, output_path,
            stream_index=args.sub_stream,
        )
        if extracted:
            extracted_path = extracted[0]
            print(f"Done: {len(extracted)} subtitle file(s) extracted.")
    else:
        if streams:
            print("\nNo text-based subtitle streams found "
                  "(or --ocr-force used).")
        else:
            print("\nNo embedded subtitle streams found.")

        # OCR fallback
        print("Falling back to OCR (hard subtitle extraction)...")
        print("(This may take a while for long videos)\n")

        try:
            from hard_subtitle_extractor import extract_hard_subtitles

            segments = extract_hard_subtitles(
                video_path,
                output_path,
                interval=args.ocr_interval,
            )

            if segments:
                extracted_path = output_path
            else:
                print("OCR: No text detected in video frames.")
        except ImportError as e:
            print(f"OCR not available: {e}")
            print("Install easyocr: pip install easyocr")
        except Exception as e:
            print(f"OCR extraction failed: {e}")

    if not extracted_path:
        print("No subtitles could be extracted.")
        sys.exit(1)

    return extracted_path


# ═══════════════════════════════════════════════════════════
#  Transcription + Translation Pipeline
# ═══════════════════════════════════════════════════════════

def _make_output_paths(video_path: Path,
                        output_arg: str | None) -> dict:
    """Build the three output file paths.

    Returns dict with keys: source, translated, bilingual.
    """
    if output_arg:
        out = Path(output_arg)
    else:
        out = video_path.with_suffix(".srt")

    stem = out.stem
    parent = out.parent

    # Remove existing language suffix if present (e.g. video.en → video)
    # to avoid video.en.src.srt
    for lang_tag in (".src", ".bi", ".zh", ".en", ".ja", ".ko"):
        if stem.endswith(lang_tag):
            stem = stem[:-len(lang_tag)]
            break

    return {
        "source":     parent / f"{stem}.src.srt",
        "translated": parent / f"{stem}.srt",
        "bilingual":  parent / f"{stem}.bi.srt",
    }


def _run_transcription(args: argparse.Namespace, video_path: Path):
    """
    Pipeline:
      1. Extract audio → transcribe → write SOURCE language SRT
         (timestamps directly from VAD, no merge/split)
      2. Translate text only (timestamps untouched)
      3. Write TRANSLATED SRT + BILINGUAL SRT
    """
    print("=" * 55)
    print(f"Processing: {video_path.name}")
    print("=" * 55)

    # ── Step 1: Extract audio ────────────────────────────
    print("\n[1/3] Extracting audio...")
    temp_dir = Path(args.temp_dir) if args.temp_dir else None

    with tempfile.NamedTemporaryFile(
        suffix=".wav", dir=temp_dir, delete=False,
    ) as tmp:
        audio_path = Path(tmp.name)

    try:
        extract_audio(video_path, audio_path)
        print(f"  OK")

        # ── Step 2: Transcribe → source SRT ──────────────
        print("\n[2/3] Transcribing audio...")
        transcriber = Transcriber(
            model_size=args.model,
            device=args.device,
        )
        segments = transcriber.transcribe(
            audio_path,
            language=args.source_lang,
            beam_size=args.beam_size,
            vad_filter=not args.no_vad,
            max_speech_duration=args.max_speech_duration,
            min_silence_duration=args.min_silence,
        )

        if not segments:
            print("Error: No speech detected in audio.")
            sys.exit(1)

        detected_lang = segments[0].get("language",
                                         args.source_lang or "unknown")
        source_lang = args.source_lang or detected_lang

        # ── Speaker diarization (optional) ──────────────────
        if args.diarize:
            print("\n[Diarization] Identifying speakers...")
            try:
                diarizer = SpeakerDiarizer(
                    hf_token=args.hf_token,
                    device=args.device if args.device != "auto" else None,
                    proxy=args.proxy,
                )
                speaker_segments = diarizer.diarize(audio_path)

                if speaker_segments:
                    count_before = len(segments)
                    segments = split_by_speaker(
                        segments, speaker_segments,
                    )
                    count_after = len(segments)
                    unique = set(s.get("speaker", "?") for s in segments)
                    print(f"  Speaker split: {count_before} → {count_after} "
                          f"segments ({len(unique)} speakers)")
            except Exception as e:
                print(f"  [warn] Diarization failed: {e}")
                print(f"  Continuing without speaker splitting...")

        # Merge short adjacent segments into sentence-level subtitles.
        # Word-level timestamps ensure merged boundaries are still precise
        # (outer edges = first word start / last word end).
        if not args.no_merge:
            count_before = len(segments)
            segments = merge_segments(
                segments,
                max_gap=0.35,      # Merge short phrases within same utterance
                max_chars=55,      # Allow sentence-level length
                max_duration=7.0,  # Up to 7s per subtitle
            )
            if count_before != len(segments):
                print(f"  Merged {count_before} → {len(segments)} segments")

        # Safety net: ensure clean transitions, min display time
        segments = polish_timestamps(
            segments,
            min_duration=1.0,   # At least 1s to be readable
            max_duration=7.0,
        )

        # Build output paths
        paths = _make_output_paths(video_path, args.output)

        # ── Write source language SRT ────────────────────
        write_srt(
            segments, paths["source"],
            title=f"Source ({source_lang}) — from {video_path.name}",
        )
        print(f"  Source SRT: {paths['source'].as_posix()}")
        print(f"  Segments: {len(segments)}, "
              f"duration: {segments[-1]['end']:.1f}s")

        # ── Step 3: Translate & write ────────────────────
        need_translate = (
            not args.no_translate
            and source_lang != args.target_lang
        )

        if need_translate:
            print(f"\n[3/3] Translating: {source_lang} → {args.target_lang}")

            # Translate text only — timestamps are NEVER modified
            translated = translate_segments(
                segments,  # Deep-copied inside, originals untouched
                source_lang=source_lang,
                target_lang=args.target_lang,
                backend=args.translator,
                ollama_model=args.ollama_model,
                ollama_host=args.ollama_host,
            )

            # Write translated SRT
            write_srt(
                translated, paths["translated"],
                title=f"Translated ({source_lang} → {args.target_lang}) — "
                      f"from {video_path.name}",
            )
            print(f"  Translated: {paths['translated'].as_posix()}")

            # Write bilingual SRT
            write_srt(
                translated, paths["bilingual"],
                title=f"Bilingual ({source_lang}/{args.target_lang}) — "
                      f"from {video_path.name}",
                bilingual=True,
            )
            print(f"  Bilingual:  {paths['bilingual'].as_posix()}")

            # Untranslated count
            untranslated = sum(
                1 for s in translated
                if s.get("original_text")
                and s["text"] == s["original_text"]
                and s["text"].strip()
            )
            if untranslated > 0:
                print(f"  [warn] {untranslated} segments remain untranslated")
        else:
            # No translation needed — source IS the target
            print(f"\n[3/3] Skipping translation "
                  f"(source={source_lang}, target={args.target_lang})")
            # Copy source as translated output for convenience
            write_srt(
                segments, paths["translated"],
                title=f"Source ({source_lang}) — from {video_path.name}",
            )
            print(f"  Output: {paths['translated'].as_posix()}")

    finally:
        if audio_path.exists():
            audio_path.unlink()

    print(f"\n{'=' * 55}")
    print("Generated files:")
    print(f"  Source:     {paths['source'].as_posix()}")
    if need_translate:
        print(f"  Translated: {paths['translated'].as_posix()}")
        print(f"  Bilingual:  {paths['bilingual'].as_posix()}")
    else:
        print(f"  Subtitle:   {paths['translated'].as_posix()}")
    print("Done!")


# ═══════════════════════════════════════════════════════════
#  Entry Point
# ═══════════════════════════════════════════════════════════

def main():
    parser = build_parser()
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        print(f"Error: Video file not found: {video_path}")
        sys.exit(1)

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        output_path = video_path.with_suffix(".srt")

    # Probe-only mode
    if args.probe_subs:
        probe_subtitle_info(video_path)
        sys.exit(0)

    # Choose pipeline
    if args.extract_sub:
        _run_extraction(args, video_path, output_path)
    else:
        _run_transcription(args, video_path)

    print(f"\n{'=' * 55}")
    print("Done!")


if __name__ == "__main__":
    main()
