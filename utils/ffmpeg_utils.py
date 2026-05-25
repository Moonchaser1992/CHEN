"""ffmpeg / ffprobe utilities for video processing."""

import json
import logging
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def get_video_metadata(video_path: str) -> dict:
    """Extract video metadata using ffprobe."""
    cmd = [
        "ffprobe",
        "-v", "quiet",
        "-print_format", "json",
        "-show_format",
        "-show_streams",
        video_path,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(result.stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError) as e:
        logger.error("ffprobe error: %s", e)
        return {}


def extract_keyframes_scene(video_path: str, output_dir: str, threshold: float = 0.3) -> list[Path]:
    """Extract keyframes at scene change points."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"select='gt(scene,{threshold})',scale=1280:-1",
        "-vsync", "vfr",
        "-frame_pts", "1",
        str(out / "scene_%03d.jpg"),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
        return sorted(out.glob("scene_*.jpg"))
    except subprocess.CalledProcessError as e:
        logger.error("Scene extraction error: %s", e)
        return []


def extract_keyframes_interval(video_path: str, output_dir: str, interval: float = 2.0) -> list[Path]:
    """Extract keyframes at regular intervals."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-i", video_path,
        "-vf", f"fps=1/{interval},scale=1280:-1",
        "-vsync", "vfr",
        str(out / "interval_%03d.jpg"),
    ]
    try:
        subprocess.run(cmd, capture_output=True, check=True)
        return sorted(out.glob("interval_*.jpg"))
    except subprocess.CalledProcessError as e:
        logger.error("Interval extraction error: %s", e)
        return []


def extract_first_last_frames(video_path: str, output_dir: str) -> list[Path]:
    """Extract the first and last frame of the video."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    # Get video duration
    meta = get_video_metadata(video_path)
    duration_str = (
        meta.get("format", {}).get("duration")
        or meta.get("streams", [{}])[0].get("duration", "0")
    )
    duration = float(duration_str)

    frames = []
    # First frame
    first_path = out / "frame_first.jpg"
    try:
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-vframes", "1", "-q:v", "2", str(first_path)],
            capture_output=True, check=True,
        )
        frames.append(first_path)
    except subprocess.CalledProcessError:
        pass

    # Last frame
    if duration > 1:
        last_path = out / "frame_last.jpg"
        try:
            subprocess.run(
                ["ffmpeg", "-ss", str(duration - 0.5), "-i", video_path,
                 "-vframes", "1", "-q:v", "2", str(last_path)],
                capture_output=True, check=True,
            )
            frames.append(last_path)
        except subprocess.CalledProcessError:
            pass

    return frames


def extract_audio(video_path: str, output_path: str) -> Optional[str]:
    """Extract audio track as MP3."""
    try:
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-q:a", "2", "-map", "a", output_path, "-y"],
            capture_output=True, check=True,
        )
        return output_path
    except subprocess.CalledProcessError as e:
        logger.warning("Audio extraction failed (may be silent video): %s", e)
        return None


def get_audio_info(video_path: str) -> dict:
    """Get audio stream info: sample rate, channels, bitrate."""
    meta = get_video_metadata(video_path)
    for stream in meta.get("streams", []):
        if stream.get("codec_type") == "audio":
            return {
                "codec": stream.get("codec_name"),
                "sample_rate": stream.get("sample_rate"),
                "channels": stream.get("channels"),
                "bitrate": stream.get("bit_rate"),
            }
    return {}


def concat_videos(input_files: list[str], output_path: str, transition: str = "fade") -> bool:
    """Concatenate multiple video clips with optional transition."""
    if not input_files:
        return False

    if len(input_files) == 1:
        subprocess.run(["cp", input_files[0], output_path], check=True)
        return True

    # Build concat filter
    list_file = Path(output_path).parent / "concat_list.txt"
    with open(list_file, "w") as f:
        for path in input_files:
            f.write(f"file '{Path(path).absolute()}'\n")

    try:
        subprocess.run(
            ["ffmpeg", "-f", "concat", "-safe", "0", "-i", str(list_file),
             "-c", "copy", output_path, "-y"],
            capture_output=True, check=True,
        )
        list_file.unlink()
        return True
    except subprocess.CalledProcessError as e:
        logger.error("Concat error: %s", e)
        return False


def add_audio_to_video(video_path: str, audio_path: str, output_path: str, volume: float = 0.3) -> bool:
    """Overlay background music onto video."""
    try:
        subprocess.run(
            ["ffmpeg", "-i", video_path, "-i", audio_path,
             "-filter_complex", f"[1:a]volume={volume}[a];[0:a][a]amix=inputs=2:duration=first",
             "-c:v", "copy", output_path, "-y"],
            capture_output=True, check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        logger.error("Audio overlay error: %s", e)
        return False


def apply_color_grade(video_path: str, output_path: str,
                      saturation: float = 1.1, contrast: float = 1.05,
                      brightness: float = 0.0) -> bool:
    """Apply basic color grading via ffmpeg eq filter."""
    try:
        filters = [
            f"eq=saturation={saturation}:contrast={contrast}:brightness={brightness}"
        ]
        subprocess.run(
            ["ffmpeg", "-i", video_path,
             "-vf", ",".join(filters),
             "-c:a", "copy", output_path, "-y"],
            capture_output=True, check=True,
        )
        return True
    except subprocess.CalledProcessError as e:
        logger.error("Color grade error: %s", e)
        return False
