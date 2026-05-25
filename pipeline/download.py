"""Step 2: Download Douyin videos.

Primary method: Playwright browser automation (handles Douyin JS-rendered pages).
Fallback: yt-dlp with browser cookies.
"""

import json
import logging
from pathlib import Path
from typing import Optional

from utils.api_clients import (
    download_douyin_video,
    download_douyin_via_playwright,
    get_douyin_video_info,
)

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/downloads")


def _sanitize_filename(name: str) -> str:
    """Remove unsafe characters from filename."""
    return "".join(c for c in name if c.isalnum() or c in "._- ")[:80].strip()


def download_video(
    url: str = None,
    video_id: str = None,
    config: dict = None,
) -> Optional[Path]:
    """Download a Douyin video.

    Tries Playwright (handles JS-rendered pages), then falls back to yt-dlp.

    Args:
        url: Douyin video URL (share link or full URL).
        video_id: Video ID (alternative to URL).
        config: Pipeline configuration.

    Returns:
        Path to downloaded video file, or None if failed.
    """
    if not url and not video_id:
        logger.error("Either url or video_id is required")
        return None

    if video_id and not url:
        url = f"https://www.douyin.com/video/{video_id}"

    logger.info("Downloading: %s", url[:80])

    # Method 1: Playwright browser automation
    try:
        video_path = download_douyin_via_playwright(url, OUTPUT_DIR)
        if video_path:
            logger.info("Downloaded: %s (%.1f MB)", video_path.name, video_path.stat().st_size / 1e6)
            return video_path
    except Exception as e:
        logger.warning("Playwright download failed: %s", e)

    # Method 2: yt-dlp
    try:
        video_path = download_douyin_video(url, OUTPUT_DIR)
        if video_path:
            info = get_douyin_video_info(url)
            if info:
                meta_path = OUTPUT_DIR / f"{video_path.stem}_meta.json"
                with open(meta_path, "w", encoding="utf-8") as f:
                    json.dump(info, f, ensure_ascii=False, indent=2)
            logger.info("Downloaded: %s (%.1f MB)", video_path.name, video_path.stat().st_size / 1e6)
            return video_path
    except Exception as e:
        logger.warning("yt-dlp download failed: %s", e)

    logger.error("All download methods failed for: %s", url)
    return None
