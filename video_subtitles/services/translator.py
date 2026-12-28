"""Translation layer using multiple engines (Google/DeepL) with multi-key support."""

import hashlib
import json
import re
import time
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from deep_translator import GoogleTranslator
try:
    import deepl
except ImportError:
    deepl = None

from tqdm.auto import tqdm
from utils.atomic import atomic_write

# Import central config
sys.path.append(str(Path(__file__).parent.parent.parent))
try:
    import config
except ImportError:
    class ConfigMock:
        SOURCE_LANGUAGE = "ja"
        TARGET_LANGUAGE = "ko"
        TRANSLATION_BATCH_SIZE = 50
        MAX_CHARS_PER_BATCH = 4000
        TRANSLATION_ENGINE = "google"
        DEEPL_API_KEY = ""
        WORK_DIR = "work"
    config = ConfigMock()


class JapaneseToKoreanTranslator:
    """Wraps deep-translator and DeepL official SDK with Multi-Key rotation."""

    def __init__(self, source: str = None, target: str = None):
        self.source = (source or config.SOURCE_LANGUAGE).upper()
        self.target = (target or config.TARGET_LANGUAGE).upper()
        self.engine = config.TRANSLATION_ENGINE.lower()
        self.progress_dir = Path(config.WORK_DIR)
        self.progress_file = self.progress_dir / "translation_progress.json"

        # Multi-Key Support
        all_keys = [k.strip() for k in config.DEEPL_API_KEY.split(",") if k.strip()]
        self.key_pool = all_keys
        self.current_key_index = 0

        self.deepl_client: Optional[deepl.Translator] = None
        self.google_client = None

        self._init_engine()

    def _get_progress_file(self, progress_key: Optional[str]) -> Path:
        if not progress_key:
            return self.progress_dir / "translation_progress.json"
        digest = hashlib.sha1(progress_key.encode("utf-8")).hexdigest()[:12]
        return self.progress_dir / f"translation_progress_{digest}.json"

    def _init_engine(self) -> None:
        """Initialize or rotate the translation engine."""
        self.deepl_client = None
        if self.engine == "deepl" and deepl and self.key_pool:
            while self.current_key_index < len(self.key_pool):
                try:
                    current_key = self.key_pool[self.current_key_index]
                    self.deepl_client = deepl.Translator(current_key)
                    print(f"[INIT] DeepL Engine (Key {self.current_key_index + 1}/{len(self.key_pool)})")
                    return
                except Exception as e:
                    print(f"[WARN] Failed to init DeepL Key {self.current_key_index + 1}: {e}")
                    self.current_key_index += 1
            print("🚨 All DeepL API Keys failed to initialize. Falling back to Google Translate.")
            self.engine = "google"

        self.google_client = GoogleTranslator(source=self.source.lower(), target=self.target.lower())
        print("[INIT] Google Translator (Backup)" if self.key_pool else "[INIT] Google Translator")

    def _rotate_key(self) -> bool:
        """Switch to the next DeepL key if available, else fall back to Google."""
        self.current_key_index += 1
        if self.current_key_index < len(self.key_pool):
            print(f"🔄 Rotating DeepL API Key... (Switching to Key {self.current_key_index + 1})")
            self._init_engine()
            return self.engine == "deepl"
        print("🚨 All DeepL API Keys exhausted. Falling back to Google Translate.")
        self.engine = "google"
        self._init_engine()
        return False

    def get_usage(self) -> str:
        """Fetch current DeepL API usage (characters)."""
        if self.engine == "deepl" and self.deepl_client:
            try:
                usage = self.deepl_client.get_usage()
                if usage.character:
                    return f"{usage.character.count:,} / {usage.character.limit:,} characters (Key {self.current_key_index + 1})"
            except Exception:
                pass
        return "N/A (Google Translate)"

    @staticmethod
    def _clean_translation(text: str) -> str:
        cleaned = re.sub(r"[ \t]+", " ", text).strip()
        return cleaned

    def _translate_google_aligned(self, texts: List[str]) -> List[str]:
        """Translate via Google Translate while guaranteeing 1-to-1 line alignment."""
        if not texts:
            return []
        sanitized = [" ".join(t.splitlines()).strip() for t in texts]
        combined_text = "\n".join(sanitized)
        translated_batch = self.google_client.translate(combined_text) or ""
        lines = [self._clean_translation(line) for line in translated_batch.splitlines() if line.strip() or len(sanitized) == 1]

        if len(lines) == len(sanitized):
            return lines

        if len(sanitized) == 1:
            return [self._clean_translation(" ".join(translated_batch.splitlines()))]

        mid = len(sanitized) // 2
        return self._translate_google_aligned(sanitized[:mid]) + self._translate_google_aligned(sanitized[mid:])

    def _translate_batch(self, texts: List[str], context: Optional[str] = None) -> List[str]:
        if not texts:
            return []

        while self.engine == "deepl" and self.deepl_client:
            try:
                kwargs: Dict[str, Any] = {
                    "source_lang": self.source,
                    "target_lang": self.target,
                    "preserve_formatting": True,
                }
                if context:
                    kwargs["context"] = context

                try:
                    result = self.deepl_client.translate_text(texts, **kwargs)
                except Exception as ctx_err:
                    # Retry without context if the API/endpoint rejects the context parameter
                    if context and "context" in str(ctx_err).lower():
                        kwargs.pop("context", None)
                        result = self.deepl_client.translate_text(texts, **kwargs)
                    else:
                        raise

                if isinstance(result, list):
                    return [self._clean_translation(r.text) for r in result]
                return [self._clean_translation(result.text)] if hasattr(result, "text") else [self._clean_translation(str(result))]

            except deepl.QuotaExceededException:
                print(f"\n⚠️  Key {self.current_key_index + 1} Quota Exceeded!")
                if not self._rotate_key():
                    break
            except Exception as e:
                print(f"\n[ERROR] DeepL API Error: {e}")
                if not self._rotate_key():
                    break

        return self._translate_google_aligned(texts)

    def translate_segments(
        self,
        segments: List[Dict[str, Any]],
        progress_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        if not segments:
            return []

        self.progress_file = self._get_progress_file(progress_key)
        self.progress_file.parent.mkdir(parents=True, exist_ok=True)
        original = [(s["start"], s["end"], s["text"]) for s in segments]
        fingerprint = hashlib.sha256(json.dumps([self.source, self.target, original]).encode()).hexdigest()
        completed = self._load_progress(fingerprint, len(segments))
        pending = [i for i in range(len(segments)) if i not in completed]

        with tqdm(total=len(segments), desc="Translating", initial=len(completed)) as bar:
            for attempt in range(3):
                if not pending:
                    break
                if attempt:
                    time.sleep(attempt)
                failed = []
                pos = 0
                consecutive_errors = 0
                while pos < len(pending):
                    indices = []
                    size = 0
                    # Retry smaller groups, then isolate individual failed lines.
                    limit = max(1, config.TRANSLATION_BATCH_SIZE // (2 ** attempt))
                    if attempt == 2:
                        limit = 1
                    while pos < len(pending) and len(indices) < limit:
                        idx = pending[pos]
                        cost = len(segments[idx]["text"]) + 1
                        if indices and (size + cost > config.MAX_CHARS_PER_BATCH or idx != indices[-1] + 1):
                            break
                        indices.append(idx)
                        size += cost
                        pos += 1

                    first = indices[0]
                    context = " ".join(s["text"] for s in segments[max(0, first-3):first])[-400:]
                    try:
                        lines = self._translate_batch([segments[i]["text"] for i in indices], context or None)
                        if len(lines) != len(indices):
                            raise ValueError("Translation count mismatch")
                    except Exception as exc:
                        print(f"[WARN] Translation attempt {attempt + 1} failed: {exc}")
                        failed.extend(indices)
                        consecutive_errors += 1
                        if consecutive_errors >= 3:
                            # Stop hammering an unavailable provider. Keep untouched lines pending.
                            failed.extend(pending[pos:])
                            break
                        continue
                    consecutive_errors = 0
                    for idx, line in zip(indices, lines):
                        if isinstance(line, str) and line.strip() and line.strip() != "[Error]":
                            completed[idx] = line.strip()
                            bar.update(1)
                        else:
                            failed.append(idx)
                    atomic_write(self.progress_file, json.dumps(
                        {"source_id": fingerprint, "translations": completed}, ensure_ascii=False
                    ))
                pending = failed

        return [{**seg, "text": completed.get(i, "[Error]")} for i, seg in enumerate(segments)]

    def _load_progress(self, fingerprint: str, count: int) -> Dict[int, str]:
        try:
            data = json.loads(self.progress_file.read_text(encoding="utf-8"))
            if data.get("source_id") == fingerprint:
                return {int(i): text for i, text in data["translations"].items()
                        if 0 <= int(i) < count and isinstance(text, str) and text.strip() and text != "[Error]"}
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            pass
        return {}

    def finish(self) -> None:
        """Clear the checkpoint only after the final subtitle was saved."""
        self.progress_file.unlink(missing_ok=True)
