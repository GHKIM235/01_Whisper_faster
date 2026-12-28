"""Extract an audio track from a video file using ffmpeg."""

import json
import wave
from tempfile import NamedTemporaryFile
from utils.atomic import atomic_write
from pathlib import Path
import subprocess


def extract_audio(video_path: Path, output_dir: Path) -> Path:
    """
    Extract mono 16kHz WAV audio from the video.
    Returns the path to the extracted audio file.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = output_dir / f"{video_path.stem}_audio.wav"

    stamp = output_dir / "audio_cache.json"
    stat = video_path.stat()
    source = [str(video_path.resolve()), stat.st_size, stat.st_mtime_ns]
    if stamp.exists() and audio_path.exists():
        try:
            if json.loads(stamp.read_text(encoding="utf-8")) == [source, _wav_info(audio_path)]:
                print("[CACHE] Reusing verified audio")
                return audio_path
        except (ValueError, OSError, wave.Error, EOFError):
            pass

    with NamedTemporaryFile(dir=output_dir, suffix=".wav", delete=False) as tmp:
        temp = Path(tmp.name)
    print(f"Extracting audio from: {video_path.name}")
    command = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        "-y",
        "-i",
        str(video_path),
        "-vn",          # No video
        "-ac",
        "1",           # Mono
        "-ar",
        "16000",       # 16kHz
        "-acodec",
        "pcm_s16le",    # Ensure high compatibility PCM
        str(temp),
    ]

    try:
        # FFmpeg prints UTF-8 paths even when Windows defaults to CP949.
        subprocess.run(
            command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
            encoding="utf-8", errors="replace",
        )
        info = _wav_info(temp)
        stamp.unlink(missing_ok=True)
        temp.replace(audio_path)
        atomic_write(stamp, json.dumps([source, info]))
    except subprocess.CalledProcessError as e:
        err_msg = (e.stderr or "").strip()
        print(f"[ERROR] ffmpeg failed: {e}")
        if err_msg:
            print(f"[ERROR] ffmpeg stderr: {err_msg}")
        raise RuntimeError(f"Could not extract audio from {video_path}")

    finally:
        temp.unlink(missing_ok=True)
    return audio_path


def _wav_info(path: Path) -> list[int]:
    with wave.open(str(path), "rb") as wav:
        frames = wav.getnframes()
        if (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2) or not frames:
            raise ValueError("Invalid PCM format or empty WAV")
        wav.setpos(frames - 1)
        if len(wav.readframes(1)) != 2:
            raise ValueError("Truncated WAV")
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns, frames]
