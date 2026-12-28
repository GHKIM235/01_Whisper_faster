"""Whisper transcription service optimized with hardware control settings."""

import os
import torch
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
from faster_whisper import BatchedInferencePipeline, WhisperModel
from faster_whisper.audio import decode_audio
from tqdm.auto import tqdm
import pynvml

# Import central config
sys.path.append(str(Path(__file__).parent.parent.parent))
try:
    import config
except ImportError:
    class ConfigMock:
        MODEL_NAME = "medium"
        SOURCE_LANGUAGE = "ja"
        USE_VAD_FILTER = True
        DEVICE = "auto"
        COMPUTE_TYPE = "auto"
    config = ConfigMock()

# Windows-specific DLL handling
if os.name == "nt":
    CUDA_DLL_HANDLE = None
    CUDA_DEFAULT_PATH = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4\bin")
    CUDA_ENV_PATH = os.environ.get("CUDA_DLL_DIR")
    CUDA_PATH_CANDIDATES = [Path(CUDA_ENV_PATH) if CUDA_ENV_PATH else None, CUDA_DEFAULT_PATH]
    for candidate in CUDA_PATH_CANDIDATES:
        if candidate and candidate.exists():
            try:
                CUDA_DLL_HANDLE = os.add_dll_directory(str(candidate))
                break
            except Exception: pass

class WhisperTranscriber:
    """A wrapper around faster-whisper with hardware-aware transcription."""

    def __init__(self, model_name: Optional[str] = None):
        self.model_name = model_name or config.MODEL_NAME
        self.gpu_info_available = False
        
        try:
            pynvml.nvmlInit()
            self.gpu_handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            self.gpu_info_available = True
        except:
            pass

        if config.DEVICE == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = config.DEVICE
            
        if config.COMPUTE_TYPE == "auto" or (self.device == "cpu" and config.COMPUTE_TYPE == "float16"):
            self.compute_type = "float16" if self.device == "cuda" else "int8"
        else:
            self.compute_type = config.COMPUTE_TYPE
            
        print(f"[INIT] Whisper [Device: {self.device} | Precision: {self.compute_type} | Model: {self.model_name}]")
        self.model = self._load_model()

    def _get_gpu_stats(self) -> str:
        if not self.gpu_info_available or self.device != "cuda":
            return ""
        try:
            util = pynvml.nvmlDeviceGetUtilizationRates(self.gpu_handle).gpu
            mem = pynvml.nvmlDeviceGetMemoryInfo(self.gpu_handle)
            vram_gb = mem.used / (1024**3)
            return f" | GPU: {util:2d}% | VRAM: {vram_gb:4.1f}GB"
        except:
            return ""

    def _load_model(self) -> WhisperModel:
        return WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
        )

    @staticmethod
    def _is_cjk_language(lang: Optional[str]) -> bool:
        return (lang or "").lower() in {"ja", "zh", "ko", "yue"}

    @staticmethod
    def _is_hallucination(text: str) -> bool:
        """Filter out empty, punctuation-only, or heavily repeated hallucination artifacts."""
        stripped = text.strip()
        if not stripped:
            return True
        if all(ch in ".,!?。、！？…・ー-~〜♪♫()[]「」『』 " for ch in stripped):
            return True
        # Detect short phrase repeated 4+ times consecutively (e.g. "ああああ" / "はい はい はい はい")
        if len(stripped) >= 8:
            for unit_len in (1, 2, 3, 4):
                unit = stripped[:unit_len]
                if unit.strip() and stripped.count(unit) * unit_len >= len(stripped) * 0.85 and len(stripped) // unit_len >= 5:
                    return True
        return False

    def _split_segment_words(self, segment: Any) -> List[Dict[str, Any]]:
        """Split a Whisper segment into natural, readable subtitle chunks."""
        max_segment_duration = 6.5
        max_gap_duration = 1.0
        max_chars = 36
        sentence_end_punct = set("。！？.!?")
        clause_punct = set("、,，")
        is_cjk = self._is_cjk_language(config.SOURCE_LANGUAGE)

        if not getattr(segment, "words", None):
            text = segment.text.strip()
            if self._is_hallucination(text):
                return []
            return [{"start": segment.start, "end": segment.end, "text": text}]

        chunks: List[Dict[str, Any]] = []
        current_tokens: List[str] = []
        sub_start = segment.words[0].start

        for i, word in enumerate(segment.words):
            token = word.word.strip() if is_cjk else word.word
            if token:
                current_tokens.append(token)

            joined = ("".join(current_tokens) if is_cjk else "".join(current_tokens).strip()).strip()
            is_last_word = i == len(segment.words) - 1
            gap_to_next = 0.0 if is_last_word else max(0.0, segment.words[i + 1].start - word.end)
            duration_so_far = word.end - sub_start
            last_char = token[-1] if token else ""

            hit_sentence_end = last_char in sentence_end_punct and (duration_so_far >= 0.9 or len(joined) >= 8)
            hit_clause_limit = last_char in clause_punct and len(joined) >= 22
            hit_hard_limit = gap_to_next > max_gap_duration or duration_so_far > max_segment_duration or len(joined) >= max_chars

            if is_last_word or hit_sentence_end or hit_clause_limit or hit_hard_limit:
                if joined and not self._is_hallucination(joined):
                    chunks.append({
                        "start": sub_start,
                        "end": max(sub_start + 0.2, word.end),
                        "text": joined,
                    })
                if not is_last_word:
                    sub_start = segment.words[i + 1].start
                    current_tokens = []

        return chunks

    def _scored_chunks(self, segment, offset=0.0):
        chunks = self._split_segment_words(segment)
        words = segment.words or []
        for chunk in chunks:
            probs = [w.probability for w in words if chunk["start"] <= w.start < chunk["end"]]
            chunk.update(
                start=chunk["start"] + offset, end=chunk["end"] + offset,
                avg_logprob=float(segment.avg_logprob),
                no_speech_prob=float(segment.no_speech_prob),
                compression_ratio=float(segment.compression_ratio),
                word_probability=float(np.mean(probs)) if probs else None,
            )
        return chunks

    @staticmethod
    def _suspect(chunk):
        prob = chunk["word_probability"]
        return (chunk["avg_logprob"] < -1.0 or chunk["compression_ratio"] > 2.4
                or (prob is not None and prob < 0.45)
                or (chunk["no_speech_prob"] > 0.6 and chunk["avg_logprob"] < -0.65))

    def _review(self, audio, chunks):
        reviewed = []
        for original in chunks:
            if not self._suspect(original) or original["end"] - original["start"] < 0.5:
                reviewed.append(original)
                continue
            candidates = self.transcribe_gap(audio, original["start"], original["end"])
            # Require comparable coverage and a clear confidence gain.
            if (candidates and candidates[0]["start"] <= original["start"] + 0.4
                    and candidates[-1]["end"] >= original["end"] - 0.4
                    and all(not self._suspect(c) and c["avg_logprob"] > original["avg_logprob"] + 0.15
                            for c in candidates)):
                reviewed.extend({**c, "rechecked": True} for c in candidates)
            else:
                reviewed.append(original)
        return reviewed

    def transcribe(self, audio_path: Path, mode: str = "movie", *, batch_size=1,
                   recheck=False, audio=None) -> List[Dict[str, Any]]:
        print(f"[RUN] Starting Analysis [Mode: {mode.upper()}] : {audio_path.name}")
        is_ja = (config.SOURCE_LANGUAGE or "").lower() == "ja"

        if mode.lower() == "music":
            vad_filter = False
            initial_prompt = "これは歌の歌詞です。正確に書き起こしてください。" if is_ja else None
            repetition_penalty = 1.4
            no_speech_threshold = 0.6
            condition_on_previous_text = False
            hallucination_silence_threshold = None
            vad_params = None
        else:
            # Movie/Dialogue settings: Natural readability and hallucination control
            vad_filter = config.USE_VAD_FILTER
            initial_prompt = "これは映画のセリフです。句読点をつけて自然に書き起こしてください。" if is_ja else None
            repetition_penalty = 1.1
            no_speech_threshold = 0.6
            condition_on_previous_text = False
            hallucination_silence_threshold = 2.0 if vad_filter else None
            vad_params = dict(
                threshold=0.42,              # Slightly higher recall for softer dialogue
                min_silence_duration_ms=500, # Smoother transition
                min_speech_duration_ms=200,
                speech_pad_ms=300,           # Enough padding for natural fade
            )

        if batch_size > 1 and not vad_filter:
            print("[WARN] Batch mode requires VAD. Using sequential inference.")
            batch_size = 1
        if audio is None:
            audio = decode_audio(str(audio_path))
        engine = BatchedInferencePipeline(model=self.model) if batch_size > 1 else self.model
        print(f"[RUN] Batch size {batch_size}, confidence review {recheck}")
        try:
            segments, info = engine.transcribe(
                audio,
                **({"batch_size": batch_size} if batch_size > 1 else {}),
                language=config.SOURCE_LANGUAGE,
                task="transcribe",
                beam_size=5,
                vad_filter=vad_filter,
                vad_parameters=vad_params,
                initial_prompt=initial_prompt,
                repetition_penalty=repetition_penalty,
                no_repeat_ngram_size=3,
                no_speech_threshold=no_speech_threshold,
                log_prob_threshold=-1.0,
                condition_on_previous_text=condition_on_previous_text,
                hallucination_silence_threshold=hallucination_silence_threshold,
                word_timestamps=True,
            )

            results: List[Dict[str, Any]] = []
            bar_format = "{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}{postfix}]"

            with tqdm(total=round(info.duration), desc="[ANALYZING]", unit="sec", bar_format=bar_format) as pbar:
                last_pos = 0.0
                for segment in segments:
                    results.extend(self._scored_chunks(segment))
                    delta = max(0, round(segment.end - last_pos))
                    if delta:
                        pbar.update(delta)
                    last_pos = max(last_pos, segment.end)
                    pbar.set_postfix_str(self._get_gpu_stats())
            return self._review(audio, results) if recheck else results
        except RuntimeError as e:
            if batch_size > 1 and "out of memory" in str(e).lower():
                print("[WARN] Insufficient memory for batch. Retrying sequentially.")
            elif "CUDNN_STATUS_NOT_INITIALIZED" in str(e) and self.device == "cuda":
                print("[WARN] cuDNN failure. Falling back to CPU...")
                self.device = "cpu"
                self.compute_type = "int8"
                self.model = self._load_model()
            else:
                raise
        del engine
        return self.transcribe(audio_path, mode, batch_size=1, recheck=recheck, audio=audio)

    def transcribe_gap(self, audio: np.ndarray, start_sec: float, end_sec: float) -> List[Dict[str, Any]]:
        """Decode just the target samples and restore absolute timestamps."""
        start = max(0, round(start_sec * 16000))
        stop = min(len(audio), round(end_sec * 16000))
        if stop - start < 8000:
            return []
        print(f"[RESCUE] Re-analyzing {start_sec:.2f}s - {end_sec:.2f}s")
        is_ja = (config.SOURCE_LANGUAGE or "").lower() == "ja"
        try:
            segments, _ = self.model.transcribe(
                audio[start:stop],
                language=config.SOURCE_LANGUAGE,
                vad_filter=False,
                initial_prompt="これは聞き取りにくいセリフです。" if is_ja else None,
                no_speech_threshold=0.75,
                log_prob_threshold=-1.0,
                repetition_penalty=1.05,
                no_repeat_ngram_size=0,
                condition_on_previous_text=False,
                word_timestamps=True,
            )
            results = []
            for segment in segments:
                for chunk in self._scored_chunks(segment, start / 16000):
                    chunk["end"] = min(stop / 16000, chunk["end"])
                    if (chunk["end"] > chunk["start"] and not self._suspect(chunk)
                            and chunk["no_speech_prob"] < 0.75):
                        results.append(chunk)
            return results
        except RuntimeError as exc:
            print(f"[WARN] Could not review interval: {exc}")
            return []
