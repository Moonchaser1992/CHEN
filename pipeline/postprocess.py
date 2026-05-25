"""Step 5: Post-process generated videos.

Handles:
- Concatenating multiple clips into a single video
- Adding background music (free sources)
- Applying color grading
- Adding text overlays
- Outputting the final video
"""

import json
import logging
import subprocess
import urllib.request
from pathlib import Path
from typing import Optional

from utils.ffmpeg_utils import (
    add_audio_to_video,
    apply_color_grade,
    concat_videos,
    get_video_metadata,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/generated")

# Free BGM sources (no copyright)
FREE_BGM_URLS = [
    # Pixabay nature/ambient music (free, no attribution required)
    "https://cdn.pixabay.com/audio/2022/10/25/audio_946bc21201.mp3",
    "https://cdn.pixabay.com/audio/2021/11/25/audio_2514ab8e39.mp3",
]


def _download_free_bgm(output_dir: Path) -> Optional[Path]:
    """Download free background music."""
    for url in FREE_BGM_URLS:
        try:
            filename = Path(url).name or "bgm.mp3"
            dest = output_dir / filename
            if dest.exists():
                return dest

            logger.info("Downloading free BGM: %s", url[:60])
            urllib.request.urlretrieve(url, dest)
            return dest
        except Exception as e:
            logger.warning("BGM download failed for %s: %s", url[:40], e)
    return None


def _add_text_overlay(
    video_path: str,
    text: str,
    output_path: str,
    position: str = "bottom_center",
    font_size: int = 24,
) -> bool:
    """Add text overlay to video using ffmpeg drawtext."""
    # Map positions to x:y coordinates
    positions = {
        "bottom_center": "x=(w-text_w)/2:y=h-th-60",
        "top_center": "x=(w-text_w)/2:y=60",
        "bottom_left": "x=40:y=h-th-60",
        "bottom_right": "x=w-tw-40:y=h-th-60",
        "center": "x=(w-text_w)/2:y=(h-text_h)/2",
    }
    pos = positions.get(position, positions["bottom_center"])

    # Escape special characters in text
    safe_text = text.replace("'", "\\'").replace(":", "\\:").replace("\\", "/")

    drawtext = (
        f"drawtext=text='{safe_text}':{pos}:"
        f"fontsize={font_size}:fontcolor=white@0.85:"
        f"bordercolor=black@0.4:borderw=2:"
        f"fontfile=/Windows/Fonts/simsun.ttc"
    )

    # Fallback if font not found: use default
    try:
        cmd = [
            "ffmpeg", "-i", video_path,
            "-vf", drawtext,
            "-c:a", "copy", output_path, "-y",
        ]
        subprocess.run(cmd, capture_output=True, check=True)
        return True
    except subprocess.CalledProcessError:
        # Try without custom font
        drawtext_simple = (
            f"drawtext=text='{safe_text}':{pos}:"
            f"fontsize={font_size}:fontcolor=white@0.85:"
            f"bordercolor=black@0.4:borderw=2"
        )
        try:
            subprocess.run(
                ["ffmpeg", "-i", video_path, "-vf", drawtext_simple,
                 "-c:a", "copy", output_path, "-y"],
                capture_output=True, check=True,
            )
            return True
        except subprocess.CalledProcessError as e:
            logger.warning("Text overlay failed: %s", e)
            return False


def postprocess_video(
    project_dir: str = None,
    clips: list = None,
    analysis: dict = None,
    config: dict = None,
) -> Optional[Path]:
    """Post-process generated clips into final video.

    Args:
        project_dir: Project directory with generation_meta.json.
        clips: List of generated clip paths (alternative to project_dir).
        analysis: Analysis dict for style guidance.
        config: Pipeline config.

    Returns:
        Path to final output video.
    """
    if config is None:
        config = {}

    post_cfg = config.get("postprocess", {})
    add_music = post_cfg.get("add_music", True)
    add_text = post_cfg.get("add_text", True)

    # Load project state
    if project_dir:
        project_dir = Path(project_dir)
        meta_path = project_dir / "generation_meta.json"
        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            clips = meta.get("clips", [])

            # Load analysis if available
            analysis_path = meta.get("analysis_path")
            if analysis_path and not analysis:
                try:
                    with open(analysis_path, "r", encoding="utf-8") as f:
                        analysis = json.load(f)
                except Exception:
                    pass
    else:
        project_dir = OUTPUT_DIR / "default"
        project_dir.mkdir(parents=True, exist_ok=True)

    project_dir = Path(project_dir)

    # If clips are Path objects, convert to strings
    if clips:
        clips = [str(c) if isinstance(c, Path) else c for c in clips]

    if not clips:
        logger.warning("No clips to process. If you have prompts, generate videos first:")
        logger.warning("  See: %s/generation_prompts.json", project_dir)
        return None

    logger.info("Post-processing %d clips...", len(clips))

    # === Step 1: Concatenate clips ===
    concat_path = project_dir / "concat_temp.mp4"
    if not concat_videos(clips, str(concat_path)):
        logger.error("Concatenation failed")
        return None

    current_video = concat_path

    # === Step 2: Apply color grading based on analysis ===
    if analysis and analysis.get("color_grading"):
        cg = analysis["color_grading"]
        saturation = 1.2 if cg.get("saturation") == "high" else 1.1 if cg.get("saturation") == "medium" else 1.0
        contrast = 1.1 if cg.get("contrast") == "high" else 1.05

        graded_path = project_dir / "graded_temp.mp4"
        if apply_color_grade(str(current_video), str(graded_path), saturation, contrast):
            current_video = graded_path

    # === Step 3: Add music ===
    if add_music:
        bgm_path = _download_free_bgm(project_dir)
        if bgm_path:
            music_path = project_dir / "with_music_temp.mp4"
            if add_audio_to_video(str(current_video), str(bgm_path), str(music_path), volume=0.25):
                current_video = music_path
                logger.info("Background music added")

    # === Step 4: Add text overlay ===
    if add_text and analysis:
        text_overlay = analysis.get("text_overlay", {})
        title = analysis.get("subject_matter", "")
        if text_overlay.get("has_text") and title:
            text_path = project_dir / "with_text_temp.mp4"
            if _add_text_overlay(
                str(current_video),
                title,
                str(text_path),
                position=text_overlay.get("position", "bottom_center"),
            ):
                current_video = text_path
                logger.info("Text overlay added: %s", title)

    # === Step 5: Final output ===
    from datetime import datetime

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    final_path = project_dir / f"final_{timestamp}.mp4"

    # Move current video to final path
    import shutil

    shutil.move(str(current_video), str(final_path))

    # Clean up temp files
    for tmp in project_dir.glob("*_temp.mp4"):
        if tmp != final_path:
            tmp.unlink()

    logger.info("Final video: %s", final_path)
    logger.info("Size: %.1f MB", final_path.stat().st_size / 1e6)

    return final_path
