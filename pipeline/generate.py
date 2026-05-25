"""Step 4: Generate AI videos based on analysis.

Uses 即梦/Seedance via 火山引擎方舟 (Volcengine Ark) as primary provider.
New users: register at https://console.volcengine.com/ark, search and enable
the "doubao-seedance-1.5-pro" model to get started.

When no API key is configured, falls back to saving detailed prompts
for manual use with free web tools (即梦/Bing Video Creator).
"""

import json
import logging
from pathlib import Path

from utils.api_clients import SeedanceClient
from utils.prompt_templates import build_shot_prompt

logger = logging.getLogger(__name__)

OUTPUT_DIR = Path("output/generated")


def _generate_with_seedance(
    analysis: dict,
    api_key: str,
    model: str = "doubao-seedance-1.5-pro",
    max_duration: int = 8,
) -> list[Path]:
    """Generate video clips using Seedance via 火山引擎."""
    client = SeedanceClient(api_key=api_key)
    generated = []

    # Overall prompt
    overall_prompt = analysis.get("generation_prompt", "")
    if not overall_prompt:
        shots = analysis.get("shot_breakdown", [])
        if shots:
            overall_prompt = build_shot_prompt(shots[0], analysis)

    if overall_prompt:
        logger.info("Submitting generation to Seedance...")
        task_id = client.text_to_video(
            prompt=overall_prompt,
            model=model,
            duration=min(max_duration, int(analysis.get("video_metadata", {}).get("duration_sec", 8))),
        )

        if task_id:
            logger.info("Waiting for task %s...", task_id)
            video_url = client.poll_result(task_id)

            if video_url:
                dest = OUTPUT_DIR / f"generated_{task_id[:12]}.mp4"
                if client.download_video(video_url, dest):
                    generated.append(dest)
                    logger.info("Generated: %s", dest)

    # Shot-by-shot generation
    shots = analysis.get("shot_breakdown", [])
    if len(shots) > 1:
        for i, shot in enumerate(shots[:3]):
            shot_prompt = build_shot_prompt(shot, analysis)
            logger.info("Generating shot %d/%d...", i + 1, min(len(shots), 3))

            task_id = client.text_to_video(
                prompt=shot_prompt,
                model=model,
                duration=min(5, int(shot.get("estimated_duration_sec", 5))),
            )

            if task_id:
                video_url = client.poll_result(task_id)
                if video_url:
                    dest = OUTPUT_DIR / f"shot_{i+1:02d}_{task_id[:12]}.mp4"
                    if client.download_video(video_url, dest):
                        generated.append(dest)

    return generated


def _generate_prompts_only(analysis: dict) -> dict:
    """Generate prompts for manual use with free web tools."""
    prompts = []

    overall = analysis.get("generation_prompt", "")
    if overall:
        prompts.append({
            "type": "overall",
            "prompt": overall,
            "suggested_tool": "即梦 AI (jimeng.jianying.com, 每日60积分免费) 或 可灵 (kling.kuaishou.com, 每日6次免费)",
        })

    for i, shot in enumerate(analysis.get("shot_breakdown", [])):
        prompts.append({
            "type": f"shot_{i+1}",
            "shot_description": shot,
            "prompt": build_shot_prompt(shot, analysis),
            "suggested_tool": "即梦 AI 或 可灵 AI",
        })

    return {"prompts": prompts, "note": "使用这些 prompt 在国内免费视频生成工具中使用"}


def generate_video(
    analysis_path: str = None,
    analysis: dict = None,
    config: dict = None,
) -> dict:
    """Generate AI video based on analysis report.

    Args:
        analysis_path: Path to analysis JSON file.
        analysis: Analysis dict (alternative to file path).
        config: Pipeline config with api keys.

    Returns:
        Dict with keys: 'clips', 'prompts', 'project_dir'.
    """
    if config is None:
        config = {}

    if analysis is None and analysis_path:
        with open(analysis_path, "r", encoding="utf-8") as f:
            analysis = json.load(f)

    if not analysis:
        logger.error("No analysis provided")
        return {"clips": [], "error": "no_analysis"}

    gen_cfg = config.get("generation", {})
    model = gen_cfg.get("model", "doubao-seedance-1.5-pro")
    max_duration = gen_cfg.get("max_clip_duration", 8)

    # Create project directory
    source = analysis.get("source_video", "unknown")
    project_name = Path(source).stem if source != "unknown" else "analysis"
    project_dir = OUTPUT_DIR / project_name
    project_dir.mkdir(parents=True, exist_ok=True)

    # Always save prompts as fallback
    prompts_data = _generate_prompts_only(analysis)
    prompts_path = project_dir / "generation_prompts.json"
    with open(prompts_path, "w", encoding="utf-8") as f:
        json.dump(prompts_data, f, ensure_ascii=False, indent=2)

    clips = []

    # Try Seedance via 火山引擎 if API key is configured
    api_key = config.get("seedance_api_key") or config.get("SEEDANCE_API_KEY")

    # Also check volcengine-style keys
    if not api_key:
        api_key = config.get("volcengine_api_key") or config.get("VOLCENGINE_API_KEY")
    if not api_key:
        api_key = config.get("ark_api_key") or config.get("ARK_API_KEY")

    if api_key:
        logger.info("Using Seedance (火山引擎) for video generation...")
        try:
            clips = _generate_with_seedance(
                analysis=analysis,
                api_key=api_key,
                model=model,
                max_duration=max_duration,
            )
        except Exception as e:
            logger.error("Seedance generation failed: %s", e)
    else:
        logger.info("No Seedance API key configured.")
        logger.info("免费方案：")
        logger.info("  - 即梦 AI: https://jimeng.jianying.com (每日60积分)")
        logger.info("  - 可灵 AI: https://kling.kuaishou.com (每日6次)")
        logger.info("  - 提示词已保存到: %s", prompts_path)

    # Save metadata
    clips_meta = {
        "clips": [str(c) for c in clips],
        "prompts_path": str(prompts_path),
        "analysis_path": str(analysis_path) if analysis_path else None,
    }
    with open(project_dir / "generation_meta.json", "w", encoding="utf-8") as f:
        json.dump(clips_meta, f, ensure_ascii=False, indent=2)

    return {
        "clips": clips,
        "prompts": prompts_data,
        "project_dir": str(project_dir),
        "generation_meta": clips_meta,
    }
