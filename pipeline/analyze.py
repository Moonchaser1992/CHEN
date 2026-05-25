"""Step 3: Analyze video structure using Qwen-VL vision model.

Uses 硅基流动 (SiliconFlow) — domestic accessible, OpenAI-compatible API.
New users get 2000万 tokens free. Registration: https://cloud.siliconflow.cn

Extracts keyframes via ffmpeg, sends them to Qwen-VL for multimodal analysis,
and produces a structured JSON report.
"""

import base64
import json
import logging
import re
from pathlib import Path

from utils.api_clients import SiliconFlowClient
from utils.ffmpeg_utils import (
    extract_first_last_frames,
    extract_keyframes_interval,
    extract_keyframes_scene,
    get_audio_info,
    get_video_metadata,
)
from utils.prompt_templates import ANALYSIS_SYSTEM_PROMPT

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output")
FRAMES_DIR = OUTPUT_DIR / "frames"
ANALYSIS_DIR = OUTPUT_DIR / "analysis"


def _encode_image(path: Path) -> str:
    """Base64-encode an image and return data URI."""
    with open(path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("utf-8")
    suffix = path.suffix.lower()
    mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(suffix, "image/jpeg")
    return f"data:{mime};base64,{b64}"


def _parse_analysis_response(text: str) -> dict:
    """Parse model's JSON response, handling markdown code fences."""
    json_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if json_match:
        text = json_match.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    json_match = re.search(r"\{[\s\S]*\}", text)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass
    logger.error("Failed to parse model response as JSON")
    return {"error": "parse_failed", "raw_response": text[:500]}


def analyze_video(
    video_path: str = None,
    config: dict = None,
    max_keyframes: int = 15,
    sample_interval: float = 2.0,
    scene_threshold: float = 0.3,
) -> dict:
    """Analyze a video's structure using Qwen-VL via SiliconFlow.

    Args:
        video_path: Path to the video file.
        config: Pipeline config with api keys.
        max_keyframes: Max number of frames to analyze.
        sample_interval: Seconds between interval samples.
        scene_threshold: Scene change detection sensitivity.

    Returns:
        Structured analysis dict with shot_breakdown, color_grading, etc.
    """
    if config is None:
        config = {}

    analysis_cfg = config.get("analysis", {})
    max_keyframes = analysis_cfg.get("max_keyframes", max_keyframes)
    sample_interval = analysis_cfg.get("sample_interval", sample_interval)
    scene_threshold = analysis_cfg.get("scene_threshold", scene_threshold)
    model = analysis_cfg.get("model", "Qwen/Qwen3-VL-32B-Instruct")

    video_path = Path(video_path)
    video_stem = video_path.stem
    frame_dir = FRAMES_DIR / video_stem
    frame_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Analyzing: %s", video_path.name)

    # === Phase 1: Extract metadata ===
    metadata = get_video_metadata(str(video_path))
    audio_info = get_audio_info(str(video_path))

    video_stream = None
    for s in metadata.get("streams", []):
        if s.get("codec_type") == "video":
            video_stream = s
            break

    format_info = metadata.get("format", {})
    duration = float(format_info.get("duration", video_stream.get("duration", 0) if video_stream else 0))
    resolution = f"{video_stream.get('width', '?')}x{video_stream.get('height', '?')}" if video_stream else "unknown"
    fps = video_stream.get("r_frame_rate", "unknown") if video_stream else "unknown"

    tech_meta = {
        "duration_sec": round(duration, 1),
        "resolution": resolution,
        "fps": fps,
        "codec": video_stream.get("codec_name") if video_stream else "unknown",
        "file_size_mb": round(Path(video_path).stat().st_size / 1e6, 1),
        "audio": audio_info,
    }

    logger.info("Duration: %ss, Resolution: %s", duration, resolution)

    # === Phase 2: Extract keyframes ===
    frames = []
    scene_frames = extract_keyframes_scene(str(video_path), str(frame_dir / "scenes"), scene_threshold)
    frames.extend(scene_frames[: max_keyframes // 2])
    interval_frames = extract_keyframes_interval(str(video_path), str(frame_dir / "intervals"), sample_interval)
    frames.extend(interval_frames[: max_keyframes // 2])
    fl_frames = extract_first_last_frames(str(video_path), str(frame_dir / "endpoints"))
    frames.extend(fl_frames)

    seen = set()
    unique_frames = []
    for f in frames:
        if f.exists() and f.name not in seen:
            seen.add(f.name)
            unique_frames.append(f)
    unique_frames.sort()
    unique_frames = unique_frames[:max_keyframes]

    logger.info("Extracted %d keyframes", len(unique_frames))

    # === Phase 3: Vision Analysis via SiliconFlow ===
    api_key = config.get("siliconflow_api_key") or config.get("SILICONFLOW_API_KEY")
    if not api_key:
        logger.warning("No SiliconFlow API key. Returning metadata-only analysis.")
        return {
            "video_metadata": tech_meta,
            "error": "no_api_key",
            "shot_breakdown": [],
            "generation_prompt": "beautiful natural landscape, cinematic drone shot, golden hour lighting",
        }

    client = SiliconFlowClient(api_key=api_key)

    # Build content blocks for Qwen-VL
    content_blocks = []

    tech_context = f"""Video Technical Metadata:
- Duration: {tech_meta['duration_sec']}s
- Resolution: {tech_meta['resolution']}
- FPS: {tech_meta['fps']}
- Codec: {tech_meta['codec']}
- File size: {tech_meta['file_size_mb']}MB
- Audio: {json.dumps(audio_info) if audio_info else 'No audio track'}

Below are {len(unique_frames)} keyframes extracted from this video in chronological order.
Please analyze them and return the structured JSON as specified."""

    content_blocks.append({"type": "text", "text": tech_context})

    for i, frame in enumerate(unique_frames):
        data_uri = _encode_image(frame)
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": data_uri},
        })
        content_blocks.append({
            "type": "text",
            "text": f"[Frame {i+1}/{len(unique_frames)}]",
        })

    logger.info("Sending %d frames to %s via SiliconFlow...", len(unique_frames), model)

    try:
        raw_text = client.chat_vision(
            system_prompt=ANALYSIS_SYSTEM_PROMPT,
            user_content=content_blocks,
            model=model,
            max_tokens=4096,
        )
        logger.info("Response received (%d chars)", len(raw_text))
    except Exception as e:
        logger.error("SiliconFlow API error: %s", e)
        return {
            "video_metadata": tech_meta,
            "error": f"api_error: {str(e)}",
            "shot_breakdown": [],
            "generation_prompt": "beautiful natural landscape, cinematic drone shot, golden hour lighting",
        }

    # === Phase 4: Parse and save ===
    analysis = _parse_analysis_response(raw_text)
    analysis["video_metadata"] = tech_meta
    analysis["source_video"] = str(video_path)
    analysis["model_used"] = model

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    analysis_path = ANALYSIS_DIR / f"{video_stem}_analysis.json"
    with open(analysis_path, "w", encoding="utf-8") as f:
        json.dump(analysis, f, ensure_ascii=False, indent=2)

    logger.info("Analysis saved to: %s", analysis_path)
    return analysis
