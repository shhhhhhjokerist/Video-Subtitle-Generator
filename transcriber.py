"""
Speech recognition using Faster-Whisper.
"""

from __future__ import annotations

from pathlib import Path


class Transcriber:
    """Wraps Faster-Whisper for speech-to-text transcription."""

    # Available model sizes with their approximate VRAM / RAM requirements
    MODELS = {
        "tiny":       "~1 GB RAM, fastest",
        "base":       "~1 GB RAM",
        "small":      "~2 GB RAM",
        "medium":     "~5 GB RAM",
        "large-v2":   "~10 GB RAM",
        "large-v3":   "~10 GB RAM, most accurate",
    }

    def __init__(
        self,
        model_size: str = "small",
        device: str = "auto",
        compute_type: str = "auto",
    ):
        """
        Initialize the transcriber.

        Args:
            model_size: Whisper model size (tiny/base/small/medium/large-v2/large-v3).
            device: "cpu", "cuda", or "auto" (auto-selects best available).
            compute_type: "auto", "float32", "float16", "int8_float16", "int8".
                          "auto" picks the best for the device.
        """
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = None

    def _load_model(self):
        """Lazy-load the Faster-Whisper model on first use."""
        if self._model is not None:
            return

        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeError(
                "faster-whisper is not installed. "
                "Run: pip install faster-whisper"
            )

        # Resolve device
        device = self.device
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"

        # Resolve compute_type
        compute_type = self.compute_type
        if compute_type == "auto":
            if device == "cuda":
                compute_type = "float16"
            else:
                # int8 is faster on CPU with minimal accuracy loss
                compute_type = "int8"

        print(f"Loading Faster-Whisper model: '{self.model_size}' "
              f"(device={device}, compute={compute_type})")
        print("  (first run downloads the model, this may take a while...)")

        self._model = WhisperModel(
            self.model_size,
            device=device,
            compute_type=compute_type,
        )
        print("  Model loaded.")

    def transcribe(
        self,
        audio_path: str | Path,
        language: str = None,
        beam_size: int = 5,
        vad_filter: bool = True,
        max_speech_duration: float = 6.0,
        min_silence_duration: float = 0.3,
        word_timestamps: bool = True,
    ) -> list[dict]:
        """
        Transcribe audio to text segments with word-level timing.

        Uses Faster-Whisper's word_timestamps for precise subtitle boundaries:
          - subtitle.start = first word's start time (minus tiny lead)
          - subtitle.end   = last word's end time (plus tiny trail)

        This is much more accurate than relying on VAD boundaries alone.

        Args:
            audio_path: Path to the audio file (WAV recommended).
            language: Source language code, or None for auto-detection.
            beam_size: Beam size for decoding.
            vad_filter: Enable Silero VAD to skip silent regions.
            max_speech_duration: Max continuous speech before VAD splits (seconds).
            min_silence_duration: Min silence to count as a speech boundary (seconds).
            word_timestamps: Enable per-word timing from the Whisper model.

        Returns:
            List of segment dicts: {start, end, text, language}.
            start/end are derived from word-level alignment where available,
            falling back to VAD segment boundaries.
        """
        audio_path = Path(audio_path)
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")

        self._load_model()

        print(f"Transcribing: {audio_path.name}")
        print(f"  Language: {language or 'auto-detect'}")
        print(f"  Word timestamps: {'on' if word_timestamps else 'off'}, "
              f"VAD max_speech={max_speech_duration}s")

        vad_parameters = None
        if vad_filter:
            vad_parameters = {
                "max_speech_duration_s": max_speech_duration,
                "min_silence_duration_ms": int(min_silence_duration * 1000),
                "speech_pad_ms": 50,   # Minimal — word times handle boundaries
                "threshold": 0.5,
            }

        segments_result, info = self._model.transcribe(
            str(audio_path),
            language=language,
            beam_size=beam_size,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters,
            word_timestamps=word_timestamps,
        )

        detected_lang = info.language
        print(f"  Detected language: {detected_lang} "
              f"(probability: {info.language_probability:.2%})")

        segments = []
        for seg in segments_result:
            text = seg.text.strip()
            if not text:
                continue

            # ── Use word-level timestamps for precise boundaries ──
            word_list = []
            if word_timestamps and seg.words:
                words = seg.words
                confident_words = [
                    w for w in words
                    if w.probability is None or w.probability > 0.3
                ]
                if confident_words:
                    first_word = confident_words[0]
                    last_word = confident_words[-1]

                    start = round(first_word.start - 0.06, 3)
                    if start < 0:
                        start = 0.0
                    end = round(last_word.end + 0.06, 3)
                    start = max(start, round(seg.start, 3))
                    end = min(end, round(seg.end, 3))

                    if end - start < 0.1:
                        start = round(seg.start, 3)
                        end = round(seg.end, 3)

                    # Preserve word list for diarization splitting
                    word_list = [
                        {
                            "start": round(w.start, 3),
                            "end": round(w.end, 3),
                            "word": w.word,
                        }
                        for w in confident_words
                    ]
                else:
                    start = round(seg.start, 3)
                    end = round(seg.end, 3)
            else:
                start = round(seg.start, 3)
                end = round(seg.end, 3)

            seg_data = {
                "start": start,
                "end": end,
                "text": text,
                "language": detected_lang,
            }
            if word_list:
                seg_data["words"] = word_list

            segments.append(seg_data)

        if segments:
            durations = [s["end"] - s["start"] for s in segments]
            avg_dur = sum(durations) / len(durations)
            print(f"  Transcribed {len(segments)} segments "
                  f"(avg {avg_dur:.1f}s, total {segments[-1]['end']:.1f}s)")
        else:
            print("  No speech detected")

        return segments
