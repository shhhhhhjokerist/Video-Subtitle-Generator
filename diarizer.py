"""
Speaker diarization — identify who spoke when.

Uses pyannote.audio's speaker-diarization-3.1 model.
Requires a HuggingFace READ token with gated repo access.
  https://hf.co/settings/tokens
  https://hf.co/pyannote/speaker-diarization-3.1
"""

from __future__ import annotations

from pathlib import Path


class SpeakerDiarizer:
    """Detect speaker change points in an audio file."""

    def __init__(self, hf_token: str = None, device: str = None,
                 proxy: str = None):
        self.hf_token = hf_token
        self.device = device
        self.proxy = proxy
        self._pipeline = None

    def _load_pipeline(self):
        if self._pipeline is not None:
            return

        import os
        token = self.hf_token or os.environ.get("HF_TOKEN")
        if not token:
            raise RuntimeError(
                "HF token required. Get one at https://hf.co/settings/tokens\n"
                "  python main.py video.mp4 --diarize --hf-token hf_xxx"
            )

        # Auto-detect proxy port
        if self.proxy:
            proxy = self.proxy
        else:
            proxy = os.environ.get("HTTPS_PROXY") or os.environ.get("HTTP_PROXY")
            if not proxy:
                import socket
                for port in [7890, 10809, 1080, 10808, 8118, 8888]:
                    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    s.settimeout(0.3)
                    if s.connect_ex(('127.0.0.1', port)) == 0:
                        proxy = f'http://127.0.0.1:{port}'
                        s.close()
                        break
                    s.close()

        if proxy:
            os.environ["HTTPS_PROXY"] = proxy
            os.environ["HTTP_PROXY"] = proxy
            os.environ["https_proxy"] = proxy
            os.environ["http_proxy"] = proxy

        # Patch torch BEFORE pyannote imports it — PyTorch 2.6+
        # defaults to weights_only=True which rejects pyannote classes.
        import torch
        _orig_load = torch.load
        torch.load = lambda *a, **kw: _orig_load(
            *a, **{**kw, "weights_only": False}
        )

        try:
            from pyannote.audio import Pipeline
        except ImportError:
            raise RuntimeError(
                "pyannote.audio required. Run: pip install pyannote.audio"
            )

        device = torch.device(
            self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        print(f"  Loading pyannote/speaker-diarization-3.1 on {device}...")
        self._pipeline = Pipeline.from_pretrained(
            "pyannote/speaker-diarization-3.1",
            use_auth_token=token,
        )
        self._pipeline.to(device)
        print("  Model loaded.")

    def diarize(self, audio_path: str | Path) -> list[dict]:
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio not found: {audio_path}")

        self._load_pipeline()
        print(f"  Diarizing: {audio_path.name}")

        diarization = self._pipeline(str(audio_path))
        segments = []
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            segments.append({
                "start": round(turn.start, 3),
                "end": round(turn.end, 3),
                "speaker": speaker,
            })

        segments = _merge_same_speaker(segments)

        if segments:
            unique = set(s["speaker"] for s in segments)
            print(f"  Detected {len(unique)} speakers, {len(segments)} segments")

        return segments


def _merge_same_speaker(segments: list[dict]) -> list[dict]:
    if not segments:
        return []
    merged = []
    current = dict(segments[0])
    for seg in segments[1:]:
        if seg["speaker"] == current["speaker"]:
            current["end"] = seg["end"]
        else:
            merged.append(current)
            current = dict(seg)
    merged.append(current)
    return merged


# ══════════════════════════════════════════════════════════════
#  split_by_speaker
# ══════════════════════════════════════════════════════════════

def split_by_speaker(
    segments: list[dict],
    diarization: list[dict],
    min_gap: float = 0.06,
) -> list[dict]:
    """
    Split transcription segments at speaker change points.
    Uses word-level timestamps when available for precise splitting.
    """
    if not diarization or not segments:
        return segments

    result = []
    diar_idx = 0

    for seg in segments:
        seg_start = seg["start"]
        seg_end = seg["end"]
        text = seg.get("text", "")

        change_points = []
        for i in range(diar_idx, len(diarization) - 1):
            d_curr = diarization[i]
            d_next = diarization[i + 1]
            change_time = d_curr["end"]

            if change_time <= seg_start:
                diar_idx = max(diar_idx, i)
                continue
            if change_time >= seg_end:
                break

            if d_curr["speaker"] != d_next["speaker"]:
                change_points.append({
                    "time": change_time,
                    "speaker_before": d_curr["speaker"],
                    "speaker_after": d_next["speaker"],
                })

        if not change_points:
            speaker = _dominant_speaker(seg_start, seg_end, diarization)
            result.append({**seg, "speaker": speaker})
            continue

        words = seg.get("words", [])
        prev_time = seg_start
        prev_speaker = change_points[0]["speaker_before"]
        text_after = ""

        for cp in change_points:
            cp_time = cp["time"]
            if cp_time - prev_time < 0.1:
                prev_speaker = cp["speaker_after"]
                continue
            if seg_end - cp_time < 0.1:
                break

            if words and len(words) >= 2:
                before, after = _split_text_at_time(text, words, cp_time)
            else:
                ratio = (cp_time - prev_time) / max(seg_end - prev_time, 0.01)
                mid = max(1, int(len(text) * ratio))
                before, after = _split_text_natural(text, mid)

            if before.strip():
                result.append({
                    "start": round(prev_time, 3),
                    "end": round(cp_time - min_gap, 3),
                    "text": before.strip(),
                    "speaker": prev_speaker,
                })

            prev_time = cp_time
            prev_speaker = cp["speaker_after"]
            text_after = after

        if seg_end - prev_time >= 0.1:
            remaining = text_after if (words and len(words) >= 2 and text_after) else text
            if remaining and remaining.strip():
                result.append({
                    "start": round(prev_time, 3),
                    "end": round(seg_end, 3),
                    "text": remaining.strip(),
                    "speaker": prev_speaker,
                })

    return result


def _dominant_speaker(start: float, end: float,
                       diarization: list[dict]) -> str:
    best, best_dur = "UNKNOWN", 0.0
    for d in diarization:
        o = min(end, d["end"]) - max(start, d["start"])
        if o > best_dur:
            best_dur, best = o, d["speaker"]
    return best


def _split_text_at_time(text: str, words: list[dict],
                          split_time: float) -> tuple[str, str]:
    before, after = [], []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        (before if mid < split_time else after).append(w["word"])
    if not after and before:
        mid = len(before) // 2
        after, before = before[mid:], before[:mid]
    return " ".join(before), " ".join(after)


def _split_text_natural(text: str, mid: int) -> tuple[str, str]:
    if not text or mid <= 0:
        return "", text
    if mid >= len(text):
        return text, ""
    lo, hi = max(mid - 6, 1), min(mid + 6, len(text) - 1)
    for ch in ('。！？.!?', '，、,;'):
        for i in range(mid, hi):
            if text[i] in ch:
                return text[:i+1], text[i+1:]
        for i in range(mid - 1, lo - 1, -1):
            if text[i] in ch:
                return text[:i+1], text[i+1:]
    for i in range(mid, hi):
        if text[i] == ' ':
            return text[:i], text[i+1:]
    return text[:mid], text[mid:]
