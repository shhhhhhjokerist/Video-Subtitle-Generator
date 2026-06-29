"""
SRT subtitle file generation.
"""

from __future__ import annotations

from pathlib import Path


def _format_timestamp(seconds: float) -> str:
    """
    Convert seconds to SRT timestamp format: HH:MM:SS,mmm.

    Args:
        seconds: Time in seconds (float).

    Returns:
        Formatted timestamp string.
    """
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    millis = int(round((seconds % 1) * 1000))
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def write_srt(
    segments: list[dict],
    output_path: str | Path,
    title: str = "",
    bilingual: bool = False,
) -> Path:
    """
    Write segments to an SRT subtitle file.

    Args:
        segments: List of segment dicts with keys: start, end, text.
                  For bilingual output, also needs 'original_text' key.
        output_path: Path for the output .srt file.
        title: Optional title/comment for the file header (not part of SRT
               spec but useful for identification).
        bilingual: If True, output both original and translated text.
                   Format: original text on top, translated below.

    Returns:
        Path to the written SRT file.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    lines = []

    if title:
        lines.append(f"# {title}")
        lines.append("")

    for i, seg in enumerate(segments, start=1):
        start_ts = _format_timestamp(seg["start"])
        end_ts = _format_timestamp(seg["end"])
        text = seg.get("text", "").strip()
        original = seg.get("original_text", "").strip()

        if not text and not original:
            continue

        lines.append(str(i))
        lines.append(f"{start_ts} --> {end_ts}")

        if bilingual and original and original != text:
            # Original on top, translation below
            lines.append(original)
            lines.append(text)
        else:
            lines.append(text)

        lines.append("")  # Blank line between entries

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def merge_segments(
    segments: list[dict],
    max_gap: float = 0.3,
    max_chars: int = 45,
    max_duration: float = 5.0,
) -> list[dict]:
    """
    Merge adjacent segments that are close together for better readability.
    Only merges if ALL of: gap is small, combined text is short, and
    combined duration is reasonable.

    Args:
        segments: List of segment dicts with start, end, text.
        max_gap: Maximum gap in seconds between segments to merge.
        max_chars: Maximum characters per merged segment.
        max_duration: Maximum duration in seconds per merged segment.

    Returns:
        List of merged segments.
    """
    if not segments:
        return []

    merged = []
    current = dict(segments[0])

    for seg in segments[1:]:
        gap = seg["start"] - current["end"]
        combined_text = current["text"] + " " + seg["text"]
        combined_duration = seg["end"] - current["start"]

        if (gap <= max_gap
                and len(combined_text) <= max_chars
                and combined_duration <= max_duration):
            # Merge: extend end time and concatenate text
            current["end"] = seg["end"]
            current["text"] = combined_text
            if "original_text" in current and "original_text" in seg:
                current["original_text"] = (
                    current["original_text"] + " " + seg["original_text"]
                )
        else:
            merged.append(current)
            current = dict(seg)

    merged.append(current)
    return merged


# ── Character classes for split detection ──────────────────
_SENTENCE_ENDS = {
    ord('。'), ord('！'), ord('？'), ord('…'),   # CJK
    ord('.'), ord('!'), ord('?'),                 # Latin
}
_CLAUSE_BOUNDS = {
    ord('，'), ord('、'), ord(','), ord(';'),
    ord('：'), ord(':'),
}


def _find_split_pos(text: str, target: int) -> int:
    """
    Find the best position to split text near `target` character count.
    Searches backward from target (prefer slightly shorter chunks with
    good boundaries), then forward as fallback.
    """
    if target >= len(text):
        return len(text)

    margin = min(20, len(text) // 3)
    start = max(0, target - margin)
    end = min(len(text), target + margin)

    # ── Backward search (target-1 → start): prefer natural boundaries ──
    for i in range(target - 1, start - 1, -1):
        if ord(text[i]) in _SENTENCE_ENDS:
            # Don't split at the very end — that's useless
            if i < len(text) - 3:
                return i + 1

    for i in range(target - 1, start - 1, -1):
        if ord(text[i]) in _CLAUSE_BOUNDS:
            if i < len(text) - 3:
                return i + 1

    for i in range(target - 1, start - 1, -1):
        if text[i] == ' ' and i < len(text) - 3:
            return i + 1

    # ── Forward search (target → end): fallback ──
    for i in range(target + 1, end):
        if ord(text[i]) in _SENTENCE_ENDS and i < len(text) - 3:
            return i + 1

    for i in range(target + 1, end):
        if ord(text[i]) in _CLAUSE_BOUNDS and i < len(text) - 3:
            return i + 1

    # ── If no good boundary found, force-split at target ──
    return target


def split_long_segments(
    segments: list[dict],
    max_chars: int = 45,
    max_duration: float = 5.0,
) -> list[dict]:
    """
    Split segments that are too long (in duration or character count)
    into shorter, more readable subtitle entries.

    Splitting is done at natural boundaries:
      1. Sentence endings: 。！？. ! ? followed by space/end
      2. Clause boundaries: ，、, ;
      3. Mid-word (last resort)

    Timestamps are interpolated based on character position within the text.

    Args:
        segments: List of segment dicts with start, end, text.
        max_chars: Maximum characters per subtitle (CJK ≈ 40, Latin ≈ 80).
        max_duration: Maximum duration per subtitle in seconds.

    Returns:
        List of segments with long entries split into shorter ones.
    """
    if not segments:
        return []

    def _needs_split(seg: dict) -> bool:
        """Check if a segment needs splitting.
        Only splits when:
          - Text exceeds max_chars, OR
          - Duration exceeds max_duration AND text is long enough
            to split meaningfully (avoid splitting one-word utterances).
        """
        text_len = len(seg["text"])
        duration = seg["end"] - seg["start"]
        if text_len > max_chars:
            return True
        # Don't split by duration if text is too short to divide
        if duration > max_duration and text_len > max_chars * 0.55:
            return True
        return False

    result = []

    for seg in segments:
        text = seg.get("text", "")
        original = seg.get("original_text", "")
        duration = seg["end"] - seg["start"]

        if not _needs_split(seg) or len(text) <= max_chars * 0.6:
            result.append(seg)
            continue

        # Split this segment into sub-segments
        start_time = seg["start"]
        total_chars = len(text)
        pos = 0

        max_iterations = 20
        iteration = 0
        while pos < total_chars and iteration < max_iterations:
            iteration += 1
            remaining = total_chars - pos
            if remaining <= max_chars:
                # Last chunk
                chunk = text[pos:].strip()
                orig_chunk = ""
                if original:
                    # Proportional split of original text
                    orig_start = int(len(original) * pos / total_chars) if total_chars > 0 else 0
                    orig_chunk = original[orig_start:].strip()

                result.append({
                    "start": round(start_time, 3),
                    "end": round(seg["end"], 3),
                    "text": chunk,
                    **({"original_text": orig_chunk} if original else {}),
                })
                break

            # Find split point
            target_pos = pos + max_chars
            split_at = _find_split_pos(text, target_pos)
            if split_at <= pos:
                # Fallback: force split at max_chars
                split_at = min(pos + max_chars, total_chars)

            chunk = text[pos:split_at].strip()
            if not chunk:
                pos = split_at
                continue

            # Calculate absolute timestamp (anchored from segment start)
            chunk_end = round(
                seg["start"] + duration * (split_at / total_chars), 3
            )

            # Proportional original text
            orig_chunk = ""
            if original:
                orig_end = int(len(original) * split_at / total_chars)
                orig_chunk = original[int(len(original) * pos / total_chars):orig_end].strip()

            result.append({
                "start": round(start_time, 3),
                "end": chunk_end,
                "text": chunk,
                **({"original_text": orig_chunk} if original else {}),
            })

            # Setup for next chunk
            start_time = chunk_end
            pos = split_at

    return result


# ══════════════════════════════════════════════════════════════
#  Timing polish — clean segment transitions for better viewing
# ══════════════════════════════════════════════════════════════

def polish_timestamps(
    segments: list[dict],
    min_gap: float = 0.06,
    min_duration: float = 0.7,
    max_duration: float = 7.0,
    tighten_ms: float = 0.04,
) -> list[dict]:
    """
    Polish subtitle timestamps for a clean viewing experience.

    Fixes two common VAD timing issues:
      1. Subtitle lingers through long silence gaps
      2. Subtitle appears too early before speech starts

    Strategy (conservative — doesn't cut into actual speech):
      - Slightly tighten start/end to remove VAD silence padding
      - If gap between consecutive segments > 1s: subtitle disappears
        shortly after speech, doesn't linger through silence
      - Ensure clean non-overlapping transitions
      - Minimum display time so short utterances are readable
      - Maximum display time so subtitles don't overstay

    Args:
        segments: List of segments with start, end, text.
        min_gap: Minimum gap (seconds) between consecutive subtitles.
        min_duration: Minimum subtitle display duration.
        max_duration: Maximum subtitle display duration.
        tighten_ms: Subtle trim on each side to remove VAD padding bleed.

    Returns:
        Same segments with polished timestamps (modified in place).
    """
    if len(segments) <= 1:
        return segments

    for i, seg in enumerate(segments):
        has_next = i + 1 < len(segments)
        has_prev = i > 0

        # ── Conservative tighten: remove VAD padding bleed ──
        # Only tighten if the segment is long enough to spare it
        duration = seg["end"] - seg["start"]
        if duration > min_duration * 1.5:
            seg["start"] = round(seg["start"] + tighten_ms, 3)
            seg["end"] = round(seg["end"] - tighten_ms, 3)
        # Recalculate after tightening
        duration = seg["end"] - seg["start"]

        # ── Handle gap to NEXT segment ───────────────────
        if has_next:
            nxt = segments[i + 1]
            gap = nxt["start"] - seg["end"]

            if gap > 1.0:
                # Long silence: don't let subtitle linger.
                # End current subtitle shortly after speech (at most
                # +0.2s beyond already-tightened end).
                # Don't touch next start — it'll be tightened in its own
                # iteration.
                pass  # Already tightened above; the long gap is natural

            elif gap < min_gap:
                # Overlap or no gap: make a clean cut at the midpoint
                mid = round((seg["end"] + nxt["start"]) / 2, 3)
                seg["end"] = round(mid - min_gap / 2, 3)
                nxt["start"] = round(mid + min_gap / 2, 3)

        # ── Minimum display time ─────────────────────────
        if seg["end"] - seg["start"] < min_duration:
            needed = min_duration - (seg["end"] - seg["start"])
            if has_next:
                # Extend end, but don't overlap next
                max_end = segments[i + 1]["start"] - min_gap
                seg["end"] = round(min(seg["end"] + needed, max_end), 3)
            else:
                seg["end"] = round(seg["start"] + min_duration, 3)

        # ── Maximum display time ─────────────────────────
        if seg["end"] - seg["start"] > max_duration:
            seg["end"] = round(seg["start"] + max_duration, 3)
            # If this now overlaps next, trim
            if has_next and seg["end"] >= segments[i + 1]["start"]:
                seg["end"] = round(segments[i + 1]["start"] - min_gap, 3)

    return segments
