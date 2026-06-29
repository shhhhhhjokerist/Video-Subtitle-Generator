"""
Audio and subtitle extraction using FFmpeg (via imageio-ffmpeg).
No system-level FFmpeg installation required.
"""

from __future__ import annotations

import subprocess
import os
from pathlib import Path


def _get_ffmpeg_path() -> str:
    """Get the ffmpeg binary path from imageio-ffmpeg (downloads on first use)."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        raise RuntimeError(
            "imageio-ffmpeg is not installed. Run: pip install imageio-ffmpeg"
        )


def _run_ffmpeg(args: list[str], description: str = "") -> subprocess.CompletedProcess:
    """Run ffmpeg with the given arguments."""
    ffmpeg = _get_ffmpeg_path()
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "warning", "-y"] + args
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        msg = f"FFmpeg failed ({description}): {result.stderr}"
        raise RuntimeError(msg)

    return result


def extract_audio(
    video_path: str | Path,
    output_path: str | Path,
    sample_rate: int = 16000,
) -> Path:
    """
    Extract audio from a video file as 16kHz mono WAV (optimal for Faster-Whisper).

    Args:
        video_path: Path to the input video file.
        output_path: Path for the output WAV file.
        sample_rate: Audio sample rate in Hz (default 16000 for Whisper).

    Returns:
        Path to the extracted audio file.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)

    _run_ffmpeg(
        [
            "-i", str(video_path),
            "-vn",                        # No video
            "-acodec", "pcm_s16le",        # PCM 16-bit
            "-ac", "1",                    # Mono
            "-ar", str(sample_rate),       # Sample rate
            str(output_path),
        ],
        description=f"extracting audio from {video_path.name}",
    )

    return output_path


def extract_embedded_subtitles(
    video_path: str | Path,
    output_path: str | Path,
    stream_index: int = None,
) -> list[Path]:
    """
    Extract embedded subtitle streams from a video file.

    Args:
        video_path: Path to the input video file.
        output_path: Path or directory for the output subtitle file(s).
                     If multiple streams, appends stream index to filename.
        stream_index: Specific subtitle stream index (0-based), or None for all.

    Returns:
        List of paths to extracted subtitle files.
    """
    video_path = Path(video_path)
    output_path = Path(output_path)

    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    # Probe for subtitle streams
    subtitle_streams = _probe_subtitle_streams(video_path)

    if not subtitle_streams:
        raise RuntimeError(f"No subtitle streams found in {video_path.name}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    base = output_path.stem
    ext = output_path.suffix or ".srt"

    extracted = []

    streams_to_extract = (
        [subtitle_streams[stream_index]]
        if stream_index is not None
        else subtitle_streams
    )

    for stream in streams_to_extract:
        idx = stream["index"]
        codec = stream.get("codec_name", "unknown")

        if codec == "hdmv_pgs_subtitle":
            # PGS (Blu-ray) subtitles need OCR, skip with warning
            print(f"  [warn] Stream #{idx} is PGS (image-based), "
                  f"cannot extract as text. Skipping.")
            continue

        # For multiple streams, append stream index
        if len(streams_to_extract) > 1:
            out = output_path.parent / f"{base}_stream{idx}{ext}"
        else:
            out = output_path

        try:
            _run_ffmpeg(
                [
                    "-i", str(video_path),
                    "-map", f"0:s:{stream['relative_index']}",
                    "-c:s", "srt" if codec != "subrip" else "copy",
                    str(out),
                ],
                description=f"extracting subtitle stream #{idx}",
            )
            extracted.append(out)
            print(f"  [ok]  Extracted subtitle stream #{idx} → {out}")
        except RuntimeError as e:
            print(f"  [err] Failed to extract stream #{idx}: {e}")

    return extracted


def _probe_subtitle_streams(video_path: Path) -> list[dict]:
    """Use ffprobe to list subtitle streams in a video."""
    try:
        import imageio_ffmpeg
        ffprobe = imageio_ffmpeg.get_ffmpeg_exe().replace("ffmpeg", "ffprobe")
    except ImportError:
        raise RuntimeError("imageio-ffmpeg is not installed.")

    cmd = [
        ffprobe,
        "-v", "quiet",
        "-print_format", "json",
        "-show_streams",
        "-select_streams", "s",
        str(video_path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed: {result.stderr}")

    import json
    data = json.loads(result.stdout)

    streams = data.get("streams", [])
    # Add relative_index for ffmpeg -map
    for i, s in enumerate(streams):
        s["relative_index"] = i

    return streams


def probe_subtitle_info(video_path: str | Path) -> list[dict]:
    """
    Print information about subtitle streams in a video.

    Args:
        video_path: Path to the video file.

    Returns:
        List of subtitle stream info dicts.
    """
    video_path = Path(video_path)
    streams = _probe_subtitle_streams(video_path)

    if not streams:
        print(f"No subtitle streams found in {video_path.name}")
        return []

    print(f"Subtitle streams in {video_path.name}:")
    for s in streams:
        lang = s.get("tags", {}).get("language", "unknown")
        codec = s.get("codec_name", "unknown")
        print(f"  Stream #{s['index']}: {lang} ({codec})")

    return streams
