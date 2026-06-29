"""
Translation with multiple backends:
  - Ollama (local, recommended): Qwen2.5-7B for high-quality context-aware
    translation, no API cost.
  - Google Translate (cloud, fallback): Free via deep-translator.

The Ollama translator sends segments in batches with surrounding context,
producing much more natural translations than per-segment Google Translate.
"""

from __future__ import annotations

import json
import time
from typing import Optional


# ────────────────────────────────────────────────────────────
#  Ollama Translator (local, context-aware)
# ────────────────────────────────────────────────────────────

import re
import urllib.request
import urllib.error
import socket


class OllamaTranslator:
    """Translates using a local Ollama model with context awareness."""

    def __init__(
        self,
        model: str = "qwen2.5:7b",
        host: str = "http://localhost:11434",
        timeout: int = 120,
    ):
        self.model = model
        self.host = host
        self.timeout = timeout

    def _check_ollama(self) -> bool:
        """Check if Ollama is running and the model is available."""
        try:
            req = urllib.request.Request(f"{self.host}/api/tags")
            resp = urllib.request.urlopen(req, timeout=5)
            data = json.loads(resp.read())
            models = [m["name"] for m in data.get("models", [])]

            model_available = any(
                m == self.model or m.startswith(self.model.split(":")[0])
                for m in models
            )
            if not model_available:
                print(f"  [warn] Model '{self.model}' not found in Ollama.")
                print(f"  Available models: {models}")
                print(f"  Run: ollama pull {self.model}")
            return model_available
        except Exception as e:
            print(f"  [err] Ollama not reachable at {self.host}: {e}")
            print(f"  Make sure Ollama is running: ollama serve")
            return False

    def translate_batch(
        self,
        texts: list[str],
        source_lang: str = "English",
        target_lang: str = "Chinese",
        context_before: list[str] = None,
        context_after: list[str] = None,
        retries: int = 2,
    ) -> list[str]:
        """
        Translate a batch of texts with surrounding context.
        After batch translation, individually retries any segment
        that was left untranslated (output == input).
        """
        if not texts:
            return []

        # Phase 1: Try batch translation
        result = None
        for attempt in range(retries + 1):
            try:
                result = self._try_batch_translate(
                    texts, source_lang, target_lang,
                    context_before or [], context_after or [],
                    attempt,
                )
                break
            except Exception as e:
                wait = 2 * (attempt + 1)
                print(f"  [warn] Batch translate failed "
                      f"(attempt {attempt + 1}): {e}")
                if attempt < retries:
                    print(f"         retrying in {wait}s...")
                    time.sleep(wait)

        if result is None:
            # All batch attempts failed — fall back to per-segment
            print(f"  [warn] Batch mode failed, falling back to per-segment...")
            return self._fallback_per_segment(texts, source_lang, target_lang)

        # Phase 2: Identify untranslated segments and retry individually
        untranslated = []
        for i, (original, translated) in enumerate(zip(texts, result)):
            if not original or not original.strip():
                continue
            if translated == original or translated.strip() == original.strip():
                untranslated.append(i)

        if untranslated:
            print(f"  [warn] {len(untranslated)}/{len(texts)} segments "
                  f"not translated in batch, retrying individually...")
            for i in untranslated:
                if not texts[i] or not texts[i].strip():
                    continue
                try:
                    result[i] = self._try_single_translate(
                        texts[i], source_lang, target_lang,
                    )
                    # Verify it actually changed
                    if result[i] == texts[i]:
                        print(f"    [{i+1}] still untranslated after retry")
                except Exception:
                    result[i] = texts[i]

        return result

    def _try_batch_translate(
        self,
        texts: list[str],
        source_lang: str,
        target_lang: str,
        context_before: list[str],
        context_after: list[str],
        attempt: int,
    ) -> list[str]:
        """Single attempt at batch translation."""

        # On retry, reduce context to shorten prompt (less likely to truncate)
        if attempt > 0:
            ctx_before = context_before[-1:] if context_before else []
            ctx_after = context_after[:1] if context_after else []
        else:
            ctx_before = context_before
            ctx_after = context_after

        prompt = self._build_prompt(
            texts, source_lang, target_lang,
            ctx_before, ctx_after,
        )

        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "system",
                 "content": self._system_prompt(source_lang, target_lang)},
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            # NOTE: NOT using "format": "json" — some models truncate JSON
            # under output token limits. We parse JSON from the response
            # manually with regex fallback.
            "options": {
                "temperature": 0.3,
                "num_predict": 2048,  # Enough for ~10 subtitle translations
            },
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=self.timeout)
        data = json.loads(resp.read())

        content = data.get("message", {}).get("content", "")
        if not content:
            raise ValueError("Ollama returned empty response")

        # Parse translations from the model's output
        translations = self._parse_translations(content, len(texts))

        # Map back to original order
        result = []
        for i, t in enumerate(texts):
            match = translations.get(i + 1)
            result.append(match if match else t)

        return result

    def _parse_translations(
        self,
        raw_content: str,
        expected_count: int,
    ) -> dict[int, str]:
        """
        Robustly parse translations from model output.

        Tries in order:
          1. Direct JSON parse → look for "translations" array
          2. Direct JSON parse → look for top-level array of {id, text}
          3. Regex extract [id] pattern from text
          4. Line-by-line fallback: split by newlines, match [N] prefix
        """
        content = raw_content.strip()

        # ── Method 1: Parse as JSON ──────────────────────────
        try:
            # Sometimes the response has markdown code fences
            if "```" in content:
                # Extract content between ```json ... ```
                m = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", content, re.DOTALL)
                if m:
                    content = m.group(1).strip()

            parsed = json.loads(content)

            # Case: {"translations": [{"id": 1, "text": "..."}]}
            if isinstance(parsed, dict) and "translations" in parsed:
                return self._extract_from_array(
                    parsed["translations"], expected_count,
                )

            # Case: [{"id": 1, "text": "..."}] (bare array)
            if isinstance(parsed, list):
                return self._extract_from_array(parsed, expected_count)

        except json.JSONDecodeError:
            pass

        # ── Method 2: Regex extract [N] "text" or [N] text ──
        # Matches: [1] "translated text"  OR  [1] translated text
        pattern = r'\[(\d+)\]\s*["“]?(.*?)["”]?\s*(?=\[\d+\]|$)'
        matches = re.findall(pattern, content, re.DOTALL)
        if matches:
            result = {}
            for id_str, text in matches:
                tid = int(id_str)
                text = text.strip().strip('"').strip("'").strip()
                if text and tid not in result:
                    result[tid] = text
            if len(result) >= expected_count * 0.5:  # At least half recovered
                return result

        # ── Method 3: Line-by-line with [N] prefix ───────────
        result = {}
        for line in content.split("\n"):
            line = line.strip()
            m = re.match(r'^\s*\[(\d+)\]\s*(.+)', line)
            if m:
                tid = int(m.group(1))
                text = m.group(2).strip().strip('"').strip("'").strip()
                if text and tid not in result:
                    result[tid] = text

        return result

    def _extract_from_array(
        self,
        arr: list,
        expected_count: int,
    ) -> dict[int, str]:
        """Extract {id, text} pairs from a JSON array, accepting flexible key names."""
        result = {}
        text_keys = ("text", "translation", "translated_text", "result",
                     "output", "translated", "target")

        for item in arr:
            if not isinstance(item, dict):
                continue
            tid = item.get("id") or item.get("index") or item.get("num")
            if tid is None:
                continue

            # Find the text value from any known key
            text = None
            for key in text_keys:
                if key in item and item[key]:
                    text = str(item[key]).strip()
                    break
            # Fallback: take the first string value that isn't 'id'
            if text is None:
                for key, val in item.items():
                    if key not in ("id", "index", "num") and isinstance(val, str) and val.strip():
                        text = val.strip()
                        break

            if text:
                result[int(tid)] = text

        return result

    def _fallback_per_segment(
        self,
        texts: list[str],
        source_lang: str,
        target_lang: str,
    ) -> list[str]:
        """Translate each segment individually — slow but reliable."""
        results = []
        for i, text in enumerate(texts):
            if not text or not text.strip():
                results.append(text)
                continue
            try:
                result = self._try_single_translate(
                    text, source_lang, target_lang,
                )
                results.append(result)
            except Exception:
                results.append(text)  # Last resort: keep original
        return results

    def _try_single_translate(
        self,
        text: str,
        source_lang: str,
        target_lang: str,
    ) -> str:
        """Translate one short segment. Simple prompt, high reliability."""
        prompt = (
            f"Translate this subtitle from {source_lang} to {target_lang}.\n"
            f"Keep it natural and concise. Return ONLY the translation, "
            f"no explanation.\n\n"
            f"Text: {text}\n\n"
            f"Translation:"
        )

        payload = json.dumps({
            "model": self.model,
            "messages": [
                {"role": "user", "content": prompt},
            ],
            "stream": False,
            "options": {"temperature": 0.3, "num_predict": 200},
        }).encode("utf-8")

        req = urllib.request.Request(
            f"{self.host}/api/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        resp = urllib.request.urlopen(req, timeout=30)
        data = json.loads(resp.read())
        return data.get("message", {}).get("content", text).strip()

    def _system_prompt(self, source_lang: str, target_lang: str) -> str:
        return (
            f"You are a professional subtitle translator. "
            f"Translate from {source_lang} to {target_lang}.\n\n"
            "Rules:\n"
            "1. Natural, conversational language — NOT literal translation\n"
            "2. Match tone and emotion of the original\n"
            "3. Each line ≤20 chars for Chinese, ≤70 for English\n"
            "4. Use context to resolve ambiguities\n"
            "5. For idioms/slang, find natural equivalents\n"
            "6. Preserve numbers, names, technical terms exactly\n\n"
            "Output ONLY a JSON object with this exact structure:\n"
            '{"translations": [{"id": 1, "text": "..."}, ...]}\n'
            "No other text before or after the JSON."
        )

    def _build_prompt(
        self,
        texts: list[str],
        source_lang: str,
        target_lang: str,
        context_before: list[str],
        context_after: list[str],
    ) -> str:
        lines = []

        if context_before:
            lines.append("Context (previous lines, reference only):")
            for i, t in enumerate(context_before, 1):
                lines.append(f"  [prev-{i}] {t}")
            lines.append("")

        lines.append(f"Translate {len(texts)} lines from "
                     f"{source_lang} to {target_lang}:")
        lines.append("")

        for i, t in enumerate(texts, 1):
            lines.append(f"  [{i}] {t}")

        if context_after:
            lines.append("")
            lines.append("Following context (reference only):")
            for i, t in enumerate(context_after, 1):
                lines.append(f"  [next-{i}] {t}")

        lines.append("")
        lines.append('Output EXACTLY: {"translations": [{"id":1,"text":"..."}, ...]}')

        return "\n".join(lines)


# ────────────────────────────────────────────────────────────
#  Google Translate (free, fallback)
# ────────────────────────────────────────────────────────────

def _translate_google(texts: list[str], source_lang: str, target_lang: str) -> list[str]:
    """Translate using Google Translate (deep-translator). Fallback only."""
    try:
        from deep_translator import GoogleTranslator
    except ImportError:
        return texts

    source = _normalize_google_lang(source_lang)
    target = _normalize_google_lang(target_lang)

    results = []
    for text in texts:
        if not text or not text.strip():
            results.append(text)
            continue
        try:
            translator = GoogleTranslator(source=source, target=target)
            results.append(translator.translate(text))
        except Exception:
            results.append(text)

    return results


_GOOGLE_LANG_MAP = {
    "zh": "chinese (simplified)", "zh-cn": "chinese (simplified)",
    "zh-tw": "chinese (traditional)", "en": "english", "ja": "japanese",
    "ko": "korean", "fr": "french", "de": "german", "es": "spanish",
    "ru": "russian", "ar": "arabic", "pt": "portuguese", "it": "italian",
    "th": "thai", "vi": "vietnamese", "id": "indonesian",
    "hi": "hindi", "tr": "turkish",
}


def _normalize_google_lang(code: str) -> str:
    code = code.lower().strip()
    return _GOOGLE_LANG_MAP.get(code, code)


# ────────────────────────────────────────────────────────────
#  Main translation API
# ────────────────────────────────────────────────────────────

def translate_segments(
    segments: list[dict],
    source_lang: str = "en",
    target_lang: str = "zh",
    backend: str = "ollama",
    ollama_model: str = "qwen2.5:7b",
    ollama_host: str = "http://localhost:11434",
    context_window: int = 2,
    batch_size: int = 5,
) -> list[dict]:
    """
    Translate all segments, with context awareness when using Ollama.

    Args:
        segments: List of segment dicts with 'text' key.
        source_lang: Source language code (e.g. "en").
        target_lang: Target language code (e.g. "zh").
        backend: "ollama" (local, recommended) or "google" (free API).
        ollama_model: Ollama model name.
        ollama_host: Ollama API host.
        context_window: Number of surrounding segments to include as context
                        (only for Ollama).
        batch_size: Number of segments per Ollama API call.

    Returns:
        New list of segments with translated 'text' and preserved 'original_text'.
    """
    total = len(segments)
    if total == 0:
        return []

    lang_names = {
        "en": "English", "zh": "Chinese", "ja": "Japanese",
        "ko": "Korean", "fr": "French", "de": "German",
        "es": "Spanish", "ru": "Russian", "ar": "Arabic",
    }
    src_name = lang_names.get(source_lang, source_lang)
    tgt_name = lang_names.get(target_lang, target_lang)

    print(f"Translating {total} segments: {source_lang} → {target_lang}")
    print(f"  Backend: {backend}")

    if backend == "ollama":
        translator = OllamaTranslator(model=ollama_model, host=ollama_host)

        # Quick health check
        if not translator._check_ollama():
            print("  Falling back to Google Translate...")
            backend = "google"  # Fall through to Google

    if backend == "ollama":
        return _translate_with_ollama(
            segments, translator, src_name, tgt_name,
            context_window, batch_size,
        )
    else:
        return _translate_with_google(segments, source_lang, target_lang)


def _translate_with_ollama(
    segments: list[dict],
    translator: OllamaTranslator,
    src_name: str,
    tgt_name: str,
    context_window: int,
    batch_size: int,
) -> list[dict]:
    """Translate segments using Ollama with context windows."""
    total = len(segments)
    result = []
    consecutive_errors = 0

    for batch_start in range(0, total, batch_size):
        batch_end = min(batch_start + batch_size, total)
        batch_segs = segments[batch_start:batch_end]

        # Get context from surrounding segments
        ctx_before = []
        ctx_after = []
        if context_window > 0:
            ctx_start = max(0, batch_start - context_window)
            ctx_before = [s["text"] for s in segments[ctx_start:batch_start]]
            ctx_end = min(total, batch_end + context_window)
            ctx_after = [s["text"] for s in segments[batch_end:ctx_end]]

        # Translate batch
        texts_in = [s["text"] for s in batch_segs]

        try:
            texts_out = translator.translate_batch(
                texts_in,
                source_lang=src_name,
                target_lang=tgt_name,
                context_before=ctx_before,
                context_after=ctx_after,
            )

            # Build result segments
            for seg, translated_text in zip(batch_segs, texts_out):
                new_seg = dict(seg)
                new_seg["text"] = translated_text
                new_seg["original_text"] = seg["text"]
                result.append(new_seg)

            consecutive_errors = 0

        except (socket.timeout, ConnectionError, OSError) as e:
            consecutive_errors += 1
            print(f"  [err] Ollama connection lost on batch "
                  f"{batch_start // batch_size + 1}: {e}")
            print(f"  Keeping original text for these {len(batch_segs)} segments.")

            for seg in batch_segs:
                new_seg = dict(seg)
                new_seg["original_text"] = seg["text"]
                result.append(new_seg)

            if consecutive_errors >= 3:
                print(f"  [err] Too many connection errors. "
                      f"Keeping remaining segments untranslated.")
                # Fast-forward: copy remaining segments
                for seg in segments[batch_end:]:
                    new_seg = dict(seg)
                    new_seg["original_text"] = seg["text"]
                    result.append(new_seg)
                return result

            # Wait for Ollama to recover
            time.sleep(5)

        # Progress
        progress = min(batch_end, total)
        print(f"  Translated {progress}/{total} segments "
              f"({progress * 100 // total}%)")

        # Small delay between batches to let Ollama breathe
        if batch_end < total:
            time.sleep(0.5)

    # Final: count untranslated segments
    untranslated_count = sum(
        1 for s in result
        if s.get("original_text") and s["text"] == s["original_text"]
    )
    if untranslated_count > 0:
        print(f"  [warn] {untranslated_count}/{total} segments "
              f"left untranslated after all attempts")

    return result


def _translate_with_google(
    segments: list[dict],
    source_lang: str,
    target_lang: str,
) -> list[dict]:
    """Translate using Google Translate (per-segment, fallback)."""
    total = len(segments)
    result = []

    for i, seg in enumerate(segments):
        translated = _translate_google([seg["text"]], source_lang, target_lang)[0]

        new_seg = dict(seg)
        new_seg["text"] = translated
        new_seg["original_text"] = seg["text"]
        result.append(new_seg)

        if (i + 1) % 10 == 0 or i == total - 1:
            print(f"  Translated {i + 1}/{total} segments")

        if i < total - 1:
            time.sleep(0.3)  # Rate limit

    return result
