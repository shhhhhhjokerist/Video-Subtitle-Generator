"""
OCR-based hard subtitle extraction for videos with burned-in subtitles.

Flow:
  1. Extract frames at regular intervals from the video
  2. Crop the bottom portion of each frame (subtitle area)
  3. Compare consecutive frames to detect when subtitles change
  4. OCR the frames to extract text
  5. Deduplicate and assign timestamps
"""

from __future__ import annotations

import subprocess
import os
import tempfile
import shutil
from pathlib import Path
from typing import Optional

import numpy as np


def _get_ffmpeg_path() -> str:
    """Get the ffmpeg binary path from imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError(
            "imageio-ffmpeg is not installed. Run: pip install imageio-ffmpeg"
        )


def _get_video_duration(video_path: Path) -> float:
    """Get video duration in seconds using ffprobe."""
    try:
        import imageio_ffmpeg
        ffprobe = imageio_ffmpeg.get_ffmpeg_exe().replace("ffmpeg", "ffprobe")
    except ImportError:
        raise RuntimeError("imageio-ffmpeg is not installed.")

    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    import json
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def _extract_frames(
    video_path: Path,
    output_dir: Path,
    interval: float = 0.5,
    crop_bottom_ratio: float = 0.25,
) -> list[dict]:
    """
    Extract frames from the video at a regular interval, cropping the
    bottom portion where subtitles typically appear.

    Args:
        video_path: Path to video file.
        output_dir: Directory for extracted frame images.
        interval: Seconds between frames (smaller = more frames, better
                  accuracy but slower).
        crop_bottom_ratio: Fraction of frame height to keep from the bottom
                           (e.g. 0.25 = bottom 25%).

    Returns:
        List of dicts: {path, timestamp}.
    """
    ffmpeg = _get_ffmpeg_path()

    # Use ffmpeg fps filter to extract frames at the given interval
    fps = 1.0 / interval

    # First, get video dimensions to calculate crop
    try:
        import imageio_ffmpeg
        ffprobe = imageio_ffmpeg.get_ffmpeg_exe().replace("ffmpeg", "ffprobe")
    except ImportError:
        raise RuntimeError("imageio-ffmpeg is not installed.")

    probe_cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-select_streams", "v:0",
        str(video_path),
    ]
    result = subprocess.run(probe_cmd, capture_output=True, text=True)
    import json
    stream_info = json.loads(result.stdout)
    stream = stream_info["streams"][0]
    height = int(stream["height"])

    crop_h = int(height * crop_bottom_ratio)
    crop_y = height - crop_h

    # Extract frames with crop
    output_pattern = str(output_dir / "frame_%06d.png")
    cmd = [
        ffmpeg,
        "-hide_banner", "-loglevel", "warning",
        "-i", str(video_path),
        "-vf", f"fps={fps},crop=iw:{crop_h}:0:{crop_y}",
        "-q:v", "2",  # High quality PNG
        "-y",
        output_pattern,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Frame extraction failed: {result.stderr}")

    # Build frame list with timestamps
    frames = []
    png_files = sorted(output_dir.glob("frame_*.png"))
    for i, png in enumerate(png_files):
        frames.append({
            "path": png,
            "timestamp": round(i * interval, 3),
        })

    return frames


def _ocr_frames(
    frames: list[dict],
    languages: list[str] = None,
) -> list[dict]:
    """
    Run OCR on extracted frames.

    Args:
        frames: List of frame dicts from _extract_frames.
        languages: Languages for EasyOCR, e.g. ['en', 'ch_sim'].
                   Default: ['ch_sim', 'en'].

    Returns:
        List of dicts: {timestamp, text, confidence}.
    """
    try:
        import easyocr
    except ImportError:
        raise RuntimeError(
            "easyocr is not installed. Run: pip install easyocr"
        )

    if languages is None:
        languages = ["ch_sim", "en"]

    print(f"  Initializing EasyOCR (languages: {languages})...")
    reader = easyocr.Reader(languages, gpu=True)
    print(f"  OCR running on {len(frames)} frames...")

    results = []
    for i, frame in enumerate(frames):
        img = str(frame["path"])
        try:
            ocr_result = reader.readtext(img, detail=True)
        except Exception as e:
            # Skip frames that fail OCR
            continue

        if ocr_result:
            # Combine all detected text lines
            texts = []
            total_conf = 0.0
            for bbox, text, conf in ocr_result:
                if text and conf > 0.3:  # Confidence threshold
                    texts.append(text.strip())
                    total_conf += conf

            if texts:
                combined = " ".join(texts)
                avg_conf = total_conf / len(texts)
                results.append({
                    "timestamp": frame["timestamp"],
                    "text": combined,
                    "confidence": round(avg_conf, 3),
                })

        # Progress indicator
        if (i + 1) % 50 == 0 or i == len(frames) - 1:
            print(f"    OCR progress: {i + 1}/{len(frames)} frames "
                  f"({len(results)} with text)")

    return results


def _deduplicate_and_assign_timestamps(
    ocr_results: list[dict],
    interval: float = 0.5,
    min_segment_duration: float = 0.3,
    max_gap: float = 1.0,
) -> list[dict]:
    """
    Deduplicate consecutive frames with identical text and assign
    proper start/end timestamps.

    Args:
        ocr_results: OCR results sorted by timestamp.
        interval: Frame extraction interval used.
        min_segment_duration: Minimum duration for a subtitle segment.
        max_gap: Maximum gap between segments to merge them.

    Returns:
        List of segment dicts: {start, end, text}.
    """
    if not ocr_results:
        return []

    # Group consecutive frames with the same text
    groups = []
    current_group = [ocr_results[0]]

    for i in range(1, len(ocr_results)):
        prev = ocr_results[i - 1]
        curr = ocr_results[i]

        # Check if text is the same (or very similar)
        text_same = _text_similarity(prev["text"], curr["text"]) > 0.8

        if text_same:
            current_group.append(curr)
        else:
            groups.append(current_group)
            current_group = [curr]

    groups.append(current_group)

    # Convert groups to segments
    segments = []
    for group in groups:
        # Filter out very short groups (likely noise)
        duration = len(group) * interval
        if duration < min_segment_duration and len(group) <= 2:
            continue

        # Take best text (highest confidence or longest)
        best = max(group, key=lambda x: (x["confidence"], len(x["text"])))

        segments.append({
            "start": round(group[0]["timestamp"], 3),
            "end": round(group[-1]["timestamp"] + interval, 3),
            "text": best["text"],
        })

    # Merge nearby segments (same text appearing after brief disappearance)
    merged = []
    for seg in segments:
        if merged and (seg["start"] - merged[-1]["end"]) <= max_gap:
            # Check if same text
            if _text_similarity(seg["text"], merged[-1]["text"]) > 0.7:
                merged[-1]["end"] = seg["end"]
                continue
        merged.append(seg)

    return merged


def _text_similarity(a: str, b: str) -> float:
    """Simple text similarity ratio (0-1)."""
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0

    # Use set-based Jaccard similarity for short subtitle text
    set_a = set(a.lower().split())
    set_b = set(b.lower().split())
    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a & set_b)
    union = len(set_a | set_b)
    return intersection / union if union > 0 else 0.0


def extract_hard_subtitles(
    video_path: str | Path,
    output_path: str | Path = None,
    interval: float = 0.5,
    crop_bottom_ratio: float = 0.25,
    languages: list[str] = None,
    keep_frames: bool = False,
) -> list[dict]:
    """
    Extract hard-coded (burned-in) subtitles from a video using OCR.

    Args:
        video_path: Path to video file.
        output_path: Optional output path for the SRT file.
        interval: Frame extraction interval in seconds (default 0.5).
        crop_bottom_ratio: Bottom portion of frame to OCR (default 0.25).
        languages: EasyOCR language codes (default ['ch_sim', 'en']).
        keep_frames: Keep extracted frame images for debugging.

    Returns:
        List of segment dicts: {start, end, text}.
    """
    video_path = Path(video_path)
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if languages is None:
        languages = ["ch_sim", "en"]

    print(f"Extracting hard subtitles from: {video_path.name}")
    print(f"  Frame interval: {interval}s, crop: bottom {crop_bottom_ratio:.0%}")

    # Create temp directory for frames
    temp_dir = Path(tempfile.mkdtemp(prefix="sub_frames_"))

    try:
        # Step 1: Extract frames
        print("  [1/3] Extracting frames...")
        frames = _extract_frames(video_path, temp_dir, interval, crop_bottom_ratio)
        print(f"    Extracted {len(frames)} frames")

        if not frames:
            print("  No frames extracted.")
            return []

        # Step 2: OCR
        print("  [2/3] Running OCR...")
        ocr_results = _ocr_frames(frames, languages)

        if not ocr_results:
            print("  No text detected in any frame.")
            return []

        # Step 3: Deduplicate and build segments
        print("  [3/3] Building subtitle segments...")
        segments = _deduplicate_and_assign_timestamps(ocr_results, interval)

        print(f"  Extracted {len(segments)} subtitle segments")

        if output_path and segments:
            from subtitle_writer import write_srt
            write_srt(segments, output_path,
                      title=f"OCR extracted from {video_path.name}")
            print(f"  Saved to: {output_path}")

        return segments

    finally:
        if not keep_frames:
            shutil.rmtree(temp_dir, ignore_errors=True)
        else:
            print(f"  Frames kept at: {temp_dir}")
