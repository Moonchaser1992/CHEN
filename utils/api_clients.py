"""API clients for Chinese domestic AI services.

- SiliconFlow (硅基流动): OpenAI-compatible, Qwen-VL vision models
- Seedance (即梦/火山引擎): ByteDance video generation
- UAPIS: free hotboard aggregation
"""

import json
import logging
import subprocess
import time
from pathlib import Path
from typing import Optional

import httpx
from openai import OpenAI

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output")


# ============================================================
# Video Discovery: UAPIS (unchanged, Chinese service)
# ============================================================

class UAPISClient:
    """Free hot-topic aggregation API (46 platforms, no API key needed)."""

    BASE_URL = "https://uapis.cn/api/v1"

    def __init__(self, timeout: int = 15):
        self.client = httpx.Client(timeout=timeout)

    def get_hotboard(self, platform: str = "douyin") -> list[dict]:
        """Get trending topics for a platform."""
        try:
            resp = self.client.get(
                f"{self.BASE_URL}/misc/hotboard",
                params={"type": platform},
            )
            resp.raise_for_status()
            return resp.json().get("list", [])
        except Exception as e:
            logger.error("UAPIS hotboard error: %s", e)
            return []

    def search_hotboard(self, keyword: str, platform: str = "douyin") -> list[dict]:
        """Search hot topics by keyword."""
        try:
            resp = self.client.get(
                f"{self.BASE_URL}/misc/hotboard",
                params={"type": platform, "keyword": keyword},
            )
            resp.raise_for_status()
            return resp.json().get("results", resp.json().get("list", []))
        except Exception as e:
            logger.error("UAPIS search error: %s", e)
            return []


# ============================================================
# Video Analysis: 硅基流动 SiliconFlow (Qwen-VL)
# ============================================================

class SiliconFlowClient:
    """SiliconFlow API client — OpenAI-compatible, domestic network accessible.

    Registration: https://cloud.siliconflow.cn
    New users get 2000万 tokens free.

    Available vision models (verified working):
    - Qwen/Qwen3-VL-8B-Instruct (recommended)
    """

    BASE_URL = "https://api.siliconflow.cn/v1"
    DEFAULT_MODEL = "Qwen/Qwen3-VL-8B-Instruct"

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key, base_url=self.BASE_URL)

    def chat_vision(self, system_prompt: str, user_content: list, model: str = None, max_tokens: int = 4096) -> str:
        """Send multimodal content (text + images) and get text response.

        Args:
            system_prompt: System-level instruction.
            user_content: List of content blocks in OpenAI format
                          [{"type": "text", "text": "..."}, {"type": "image_url", "image_url": {"url": "data:..."}}]
            model: Model name, defaults to Qwen3-VL-32B.
            max_tokens: Max output tokens.

        Returns:
            Text response from the model.
        """
        try:
            response = self.client.chat.completions.create(
                model=model or self.DEFAULT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=max_tokens,
                temperature=0.3,
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error("SiliconFlow API error: %s", e)
            raise


# ============================================================
# Video Generation: 火山引擎方舟 Seedance (即梦)
# ============================================================

class SeedanceClient:
    """Seedance video generation via 火山引擎方舟 (Volcengine Ark).

    Registration: https://console.volcengine.com/ark

    Available models (verified):
    - doubao-seedance-1-5-pro-251215 (recommended, text-to-video)
    - doubao-seedance-2-0-260128 (latest 2.0)
    - doubao-seedance-1-0-pro-fast-251015 (faster, cheaper)
    - doubao-seedance-1-0-lite-t2v-250428 (lite text-to-video)
    - wan2-1-14b-t2v-250225 (Wan 2.1 open source)
    """

    BASE_URL = "https://ark.cn-beijing.volces.com/api/v3"
    DEFAULT_MODEL = "doubao-seedance-1-5-pro-251215"

    def __init__(self, api_key: str, timeout: int = 60):
        self.client = httpx.Client(
            timeout=timeout,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
        )

    def text_to_video(
        self,
        prompt: str,
        model: str = None,
        duration: int = 5,
        aspect_ratio: str = "16:9",
    ) -> Optional[str]:
        """Submit a text-to-video generation task. Returns task_id."""
        try:
            payload = {
                "model": model or self.DEFAULT_MODEL,
                "content": [
                    {"type": "text", "text": prompt}
                ],
                "duration": duration,
                "aspect_ratio": aspect_ratio,
            }
            resp = self.client.post(
                f"{self.BASE_URL}/contents/generations/tasks",
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            task_id = data.get("id") or data.get("task_id")
            if not task_id:
                logger.error("Seedance response missing task_id: %s", data)
                return None
            logger.info("Seedance task submitted: %s", task_id)
            return task_id
        except Exception as e:
            logger.error("Seedance submit error: %s", e)
            return None

    def poll_result(self, task_id: str, max_wait: int = 300, poll_interval: int = 5) -> Optional[str]:
        """Poll for task completion. Returns video URL or None."""
        start = time.time()
        while time.time() - start < max_wait:
            try:
                resp = self.client.get(
                    f"{self.BASE_URL}/contents/generations/tasks/{task_id}"
                )
                resp.raise_for_status()
                data = resp.json()
                status = data.get("status", data.get("phase", ""))
                if status in ("succeeded", "SUCCEEDED", "completed"):
                    # Video URL can be in: content.video_url, output.video_url, data.output.video_url
                    video_url = (
                        data.get("content", {}).get("video_url")
                        or data.get("output", {}).get("video_url")
                        or data.get("data", {}).get("output", {}).get("video_url")
                    )
                    if not video_url:
                        video_url = data.get("content", {}).get("url")
                    if isinstance(video_url, list):
                        video_url = video_url[0] if video_url else None
                    if video_url:
                        return video_url
                    logger.error("No video URL in succeeded response: %s", list(data.keys()))
                    return None
                if status in ("failed", "FAILED", "error"):
                    error_msg = data.get("error", data.get("message", "unknown"))
                    logger.error("Seedance task failed: %s", error_msg)
                    return None
                time.sleep(poll_interval)
            except Exception as e:
                logger.error("Poll error: %s", e)
                time.sleep(poll_interval)
        logger.error("Timed out waiting for Seedance task %s", task_id)
        return None

    def download_video(self, video_url: str, dest: Path) -> bool:
        """Download generated video to destination."""
        try:
            resp = httpx.get(video_url, timeout=120)
            resp.raise_for_status()
            dest.parent.mkdir(parents=True, exist_ok=True)
            with open(dest, "wb") as f:
                f.write(resp.content)
            return True
        except Exception as e:
            logger.error("Download result error: %s", e)
            return False


# ============================================================
# Video Download: yt-dlp
# ============================================================

def download_douyin_via_playwright(url: str, output_dir: Path, timeout: int = 30000) -> Optional[Path]:
    """Download a Douyin video using Playwright browser automation.

    Douyin serves video URLs via JavaScript-rendered <video> elements
    that yt-dlp cannot access without browser cookies. This approach
    launches a real Chromium browser to extract the video source URL.
    """
    import re
    from playwright.sync_api import sync_playwright

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if "v.douyin.com" in url:
        douyin_url = url
    elif "/video/" in url:
        douyin_url = url
    else:
        douyin_url = f"https://www.douyin.com/video/{url}"

    video_urls = []

    try:
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            context = browser.new_context(
                user_agent=(
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/122.0.0.0 Safari/537.36"
                ),
                viewport={"width": 1920, "height": 1080},
                locale="zh-CN",
            )
            page = context.new_page()

            page.goto(douyin_url, wait_until="domcontentloaded", timeout=timeout)
            page.wait_for_timeout(8000)

            # Extract video source URLs from <video> and <source> elements
            source_els = page.query_selector_all("source")
            for s in source_els:
                src = s.get_attribute("src")
                if src and (".mp4" in src or "douyinvod" in src or "play" in src):
                    video_urls.append(src)

            video_el = page.query_selector("video")
            if video_el:
                src = video_el.get_attribute("src")
                if src and src not in video_urls:
                    video_urls.append(src)

            browser.close()
    except ImportError:
        logger.error("playwright not installed. Run: pip install playwright && playwright install chromium")
        return None
    except Exception as e:
        logger.error("Playwright download error: %s", e)
        return None

    if not video_urls:
        logger.error("No video URL found on page")
        return None

    # Download the best-quality video
    for video_url in video_urls:
        try:
            resp = httpx.get(video_url, timeout=120, headers={
                "User-Agent": "Mozilla/5.0",
                "Referer": "https://www.douyin.com/",
            })
            if resp.status_code == 200 and len(resp.content) > 100000:
                # Extract video ID
                vid_match = re.search(r"(?:video_id=|__vid=)(\d+)", video_url)
                vid = vid_match.group(1) if vid_match else "unknown"
                dest = output_dir / f"{vid}.mp4"
                with open(dest, "wb") as f:
                    f.write(resp.content)
                logger.info("Downloaded via Playwright: %s (%.1f MB)", dest.name, dest.stat().st_size / 1e6)
                return dest
        except Exception as e:
            logger.warning("Playwright video download failed: %s", e)

    return None


def download_douyin_video(url: str, output_dir: Path) -> Optional[Path]:
    """Download a Douyin video using yt-dlp."""
    output_dir.mkdir(parents=True, exist_ok=True)
    output_template = str(output_dir / "%(id)s.%(ext)s")

    cmd = [
        "yt-dlp", "--no-playlist", "--no-warnings", "--no-check-certificates",
        "-o", output_template, url,
    ]

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if result.returncode != 0:
            cmd_ua = cmd + ["--user-agent", "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X)"]
            result = subprocess.run(cmd_ua, capture_output=True, text=True, timeout=120)

        if result.returncode != 0:
            logger.error("yt-dlp failed: %s", result.stderr[-300:] if result.stderr else "unknown")
            return None

        # Find downloaded file
        for line in result.stdout.splitlines():
            if "Destination:" in line:
                dest_path = line.split("Destination:")[1].strip()
                p = Path(dest_path)
                if p.exists():
                    return p

        videos = sorted(output_dir.glob("*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        return videos[0] if videos else None

    except subprocess.TimeoutExpired:
        logger.error("yt-dlp timed out")
        return None
    except FileNotFoundError:
        logger.error("yt-dlp not installed. Run: pip install yt-dlp")
        return None


def get_douyin_video_info(url: str) -> Optional[dict]:
    """Extract video metadata via yt-dlp."""
    cmd = ["yt-dlp", "--dump-json", "--no-playlist", "--no-warnings", url]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if result.returncode == 0 and result.stdout.strip():
            info = json.loads(result.stdout.strip().splitlines()[0])
            return {
                "id": info.get("id", ""),
                "title": info.get("title", ""),
                "url": info.get("webpage_url", url),
                "duration": info.get("duration", 0),
                "view_count": info.get("view_count", 0),
                "like_count": info.get("like_count", 0),
                "description": info.get("description", ""),
                "uploader": info.get("uploader", ""),
                "thumbnail": info.get("thumbnail", ""),
            }
    except Exception as e:
        logger.error("yt-dlp info error: %s", e)
    return None
