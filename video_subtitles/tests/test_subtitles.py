import os
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from main import parse_options
import app_pipeline as pipeline
from utils.segment_store import save_segments
from services.audio_extractor import extract_audio
from services.gap_rescuer import GapRescuer
from services.srt_writer import _sanitize_segments, _wrap_subtitle_text
from services.transcriber import WhisperTranscriber
from services.translator import JapaneseToKoreanTranslator


def line(start, end, text):
    return dict(start=start, end=end, text=text)


class SubtitleTests(unittest.TestCase):
    def test_options(self):
        opts = parse_options(["--turbo"])[1]
        self.assertEqual((opts.model_name, opts.batch_size, opts.recheck), ("large-v3-turbo", 4, False))
        opts = parse_options(["--no-turbo"])[1]
        self.assertEqual((opts.model_name, opts.batch_size, opts.recheck), ("large-v3", 1, True))
        self.assertEqual(parse_options(["--turbo", "--batch-size", "1"])[1].batch_size, 1)

    def test_readability(self):
        raw = [line(0, 0.1, "え"), line(0.13, 0.31, "はい"), line(2, 2.1, "あ"*36)]
        out = _sanitize_segments(raw)
        self.assertEqual(len(out), 2)
        self.assertGreaterEqual(out[0]["end"], 0.8)
        self.assertEqual(raw[0]["end"], 0.1)
        self.assertTrue(all(len(x) <= 24 for x in _wrap_subtitle_text(out[1]["text"]).splitlines()))
        out = _sanitize_segments([line(0, 3, "x"*48), line(0.05, 2, "y")])
        self.assertLessEqual(out[0]["end"], out[1]["start"])

    def test_tail_rescue(self):
        model = Mock()
        model.transcribe_gap.return_value = [line(10, 11, "tail")]
        audio = np.zeros(16000 * 12)
        audio[160000:176000] = 0.1
        result = GapRescuer(model).rescue([line(0, 1, "first")], audio)
        self.assertTrue(result[-1]["rescued"])
        self.assertEqual(model.transcribe_gap.call_args.args[1:], (9.5, 11.5))

    def test_review(self):
        m = WhisperTranscriber.__new__(WhisperTranscriber)
        m.model = Mock()
        seg = SimpleNamespace(start=0, end=1, text="new", words=[], avg_logprob=-0.2,
                              no_speech_prob=0.1, compression_ratio=1)
        m.model.transcribe.return_value = ([seg], None)
        old = dict(line(2, 3, "old"), avg_logprob=-1.2, word_probability=None,
                   no_speech_prob=0.5, compression_ratio=1)
        audio = np.zeros(64000)
        out = m._review(audio, [old])[0]
        self.assertTrue(out["rechecked"])
        self.assertEqual((out["start"], out["end"]), (2, 3))
        self.assertEqual(len(m.model.transcribe.call_args.args[0]), 16000)
        seg.no_speech_prob = 0.95
        self.assertEqual(m._review(audio, [old]), [old])

    @patch("services.translator.time.sleep")
    def test_resume(self, sleep):
        with tempfile.TemporaryDirectory() as directory:
            tr = JapaneseToKoreanTranslator.__new__(JapaneseToKoreanTranslator)
            tr.progress_dir = Path(directory)
            tr.source, tr.target = "JA", "KO"
            src = [line(0, 1, "a"), line(1, 2, "b")]
            tr._translate_batch = Mock(side_effect=[["A", ""], [], RuntimeError()])
            self.assertEqual(tr.translate_segments(src)[1]["text"], "[Error]")
            tr._translate_batch = Mock(return_value=["B"])
            self.assertEqual(tr.translate_segments(src)[1]["text"], "B")
            self.assertEqual(tr._translate_batch.call_args.args[0], ["b"])
            src[0]["text"] = "c"
            tr._translate_batch = Mock(return_value=["C", "B"])
            self.assertEqual(tr.translate_segments(src)[0]["text"], "C")
            tr.finish()
            self.assertFalse(tr.progress_file.exists())

    def test_ffmpeg_utf8_error_on_korean_windows(self):
        run = subprocess.run
        message = "LTX 정리/영상.mp4"

        def failing_ffmpeg(cmd, **kwargs):
            script = f"import sys; sys.stderr.buffer.write({message.encode('utf-8')!r}); sys.exit(1)"
            return run([sys.executable, "-c", script], **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch(
            "services.audio_extractor.subprocess.run", side_effect=failing_ffmpeg
        ):
            video = Path(directory) / "영상.mp4"
            video.touch()
            with self.assertRaises(RuntimeError) as caught:
                extract_audio(video, video.parent)
            self.assertEqual(caught.exception.__context__.stderr, message)
            self.assertFalse(list(video.parent.glob("*.wav")))

    @patch("services.audio_extractor.subprocess.run")
    def test_audio_cache(self, run):
        def fake_ffmpeg(cmd, **kwargs):
            with wave.open(cmd[-1], "wb") as wav:
                wav.setparams((1, 2, 16000, 0, "NONE", ""))
                wav.writeframes(bytes(3200))
        run.side_effect = fake_ffmpeg
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            video = work / "test.mp4"
            video.write_bytes(b"one")
            wav = extract_audio(video, work)
            extract_audio(video, work)
            self.assertEqual(run.call_count, 1)
            video.write_bytes(b"changed")
            extract_audio(video, work)
            wav.write_bytes(b"bad")
            extract_audio(video, work)
            self.assertEqual(run.call_count, 3)

    def test_partial_then_success(self):
        src = [line(0, 1, "a"), line(1, 2, "b")]
        with tempfile.TemporaryDirectory() as directory, patch.object(
            pipeline, "JapaneseToKoreanTranslator"
        ) as factory, patch.multiple(pipeline.config, INPUT_DIR="input", OUTPUT_DIR="output", WORK_DIR="work"):
            old = Path.cwd()
            try:
                os.chdir(directory)
                pipeline.setup_directories()
                path = Path("output/json/demo_segments.json")
                save_segments(src, path)
                output = Path("output/demo.srt")
                output.write_text("original", encoding="utf8")
                opts = pipeline.ProcessingOptions(translate_only=True)
                tr = factory.return_value
                tr.translate_segments.return_value = [src[0], line(1, 2, "[Error]")]
                with self.assertRaises(RuntimeError):
                    pipeline.run_batch([path], opts)
                self.assertEqual(output.read_text(), "original")
                self.assertTrue(Path("output/demo.partial.srt").exists())
                tr.finish.assert_not_called()
                tr.translate_segments.return_value = src
                pipeline.run_batch([path], opts)
                tr.finish.assert_called_once()
                self.assertNotIn("[Error]", output.read_text())
                self.assertFalse(Path("output/demo.partial.srt").exists())
            finally:
                os.chdir(old)

    @patch("services.transcriber.BatchedInferencePipeline")
    def test_batch_memory_fallback(self, engine):
        m = WhisperTranscriber.__new__(WhisperTranscriber)
        m.model = Mock()
        m.model.transcribe.return_value = ([], SimpleNamespace(duration=1))
        engine.return_value.transcribe.side_effect = RuntimeError("CUDA out of memory")
        audio = np.zeros(16000)
        m.transcribe(Path("sample.wav"), batch_size=4, audio=audio)
        self.assertIs(m.model.transcribe.call_args.args[0], audio)
        self.assertEqual(engine.return_value.transcribe.call_args.kwargs["batch_size"], 4)
