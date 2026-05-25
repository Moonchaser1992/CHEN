"""Streamlit Web UI for the AI-Powered Video Pipeline.

Usage:
    streamlit run app.py
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from io import BytesIO

import streamlit as st

# Ensure ffmpeg is on PATH
FFMPEG_BIN = Path(os.path.expanduser("~/AppData/Local/ffmpeg/ffmpeg-8.1.1-essentials_build/bin"))
if FFMPEG_BIN.is_dir():
    os.environ["PATH"] = str(FFMPEG_BIN) + os.pathsep + os.environ.get("PATH", "")

OUTPUT_DIR = Path(__file__).parent / "output"

st.set_page_config(
    page_title="AI Video Pipeline",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ── Helpers ──────────────────────────────────────────────────────


def load_config():
    import yaml

    config_path = Path(__file__).parent / "config.yaml"
    if config_path.exists():
        with open(config_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f)
    return {}


def run_step(step_name: str, fn, *args, **kwargs):
    """Run a pipeline step with progress display."""
    progress = st.progress(0, f"{step_name}...")
    try:
        result = fn(*args, **kwargs)
        progress.progress(100, f"{step_name} ✓")
        return result
    except Exception as e:
        progress.progress(100, f"{step_name} ✗")
        st.error(f"{step_name} 失败: {e}")
        raise


def video_to_bytes(path: Path) -> bytes:
    with open(path, "rb") as f:
        return f.read()


def bytes_to_download_button(data: bytes, filename: str, label: str = "下载视频"):
    st.download_button(label=label, data=data, file_name=filename, mime="video/mp4")


# ── UI ────────────────────────────────────────────────────────────

st.title("🎬 AI 视频分析 + 生成管线")
st.caption("粘贴抖音链接 → 下载 → AI分析 → AI生成 → 输出成品")

# Sidebar: config
with st.sidebar:
    st.header("⚙️ 配置")

    config = load_config()
    siliconflow_key = st.text_input(
        "SiliconFlow API Key",
        value=config.get("siliconflow_api_key", ""),
        type="password",
        help="硅基流动 API Key — 用于视频 AI 分析",
    )
    seedance_key = st.text_input(
        "Seedance API Key",
        value=config.get("seedance_api_key", ""),
        type="password",
        help="火山引擎方舟 API Key — 用于 AI 视频生成",
    )

    analysis_model = st.selectbox(
        "分析模型",
        options=["Qwen/Qwen3-VL-8B-Instruct", "Qwen/Qwen2.5-VL-32B-Instruct", "Qwen/Qwen2-VL-7B-Instruct"],
        index=0,
    )
    generation_model = st.selectbox(
        "生成模型",
        options=[
            "doubao-seedance-1-5-pro-251215",
            "doubao-seedance-2-0-260128",
            "doubao-seedance-1-0-pro-fast-251015",
        ],
        index=0,
    )

    gen_duration = st.slider("生成视频时长（秒）", 3, 10, 5)
    st.divider()
    st.caption("API Key 可在 config.yaml 中持久配置")

# Main area
tab1, tab2 = st.tabs(["🚀 一键运行", "📂 历史记录"])

with tab1:
    col1, col2 = st.columns([3, 2])

    with col1:
        url = st.text_input(
            "抖音视频链接",
            placeholder="https://v.douyin.com/xxxxx/ 或 https://www.douyin.com/video/xxxxx",
            label_visibility="collapsed",
        )

    with col2:
        run_btn = st.button("开始运行管线", type="primary", use_container_width=True, disabled=not url)

    if run_btn and url:
        state = {
            "download_path": None,
            "analysis": None,
            "clips": [],
            "final_video": None,
        }

        # ── Step 1: Download ───────────────────────────────────
        st.subheader("📥 Step 1/4: 下载视频")
        with st.spinner("正在使用浏览器自动化下载视频..."):
            from pipeline.download import download_video

            video_path = download_video(url=url.strip())
            if video_path:
                state["download_path"] = video_path
                size_mb = video_path.stat().st_size / 1e6
                st.success(f"下载完成: {video_path.name} ({size_mb:.1f} MB)")

                # Preview
                with open(video_path, "rb") as f:
                    video_data = f.read()
                st.video(video_data)
                bytes_to_download_button(video_data, video_path.name, "下载原始视频")
            else:
                st.error("下载失败 — 请确认链接有效")
                st.stop()

        # ── Step 2: Analyze ─────────────────────────────────────
        st.subheader("🔍 Step 2/4: AI 分析视频")
        with st.spinner("正在提取关键帧并发送给 AI 分析..."):
            from pipeline.analyze import analyze_video

            cfg = {
                "siliconflow_api_key": siliconflow_key or config.get("siliconflow_api_key"),
                "analysis": {"model": analysis_model},
            }

            analysis = analyze_video(video_path=str(state["download_path"]), config=cfg)
            state["analysis"] = analysis

            if analysis.get("error"):
                st.warning(f"分析异常: {analysis['error']}")

            # Show key info
            meta = analysis.get("video_metadata", {})
            col_a, col_b, col_c, col_d = st.columns(4)
            col_a.metric("时长", f"{meta.get('duration_sec', '?')}s")
            col_b.metric("分辨率", meta.get("resolution", "?"))
            col_c.metric("码率", meta.get("fps", "?"))
            col_d.metric("镜头数", len(analysis.get("shot_breakdown", [])))

            # Keyframe preview
            st.caption("提取的关键帧")
            frame_dir = Path("output/frames") / state["download_path"].stem
            if frame_dir.is_dir():
                frames = sorted(frame_dir.rglob("*.jpg"))[:8]
                if frames:
                    cols = st.columns(len(frames))
                    for i, fp in enumerate(frames):
                        with cols[i]:
                            st.image(str(fp), use_container_width=True)

            # Analysis detail
            with st.expander("查看分析详情"):
                st.json(analysis)

            # Show generation prompt
            gen_prompt = analysis.get("generation_prompt", "")
            if gen_prompt:
                with st.expander("查看生成 Prompt"):
                    st.code(gen_prompt, language="text")

        # ── Step 3: Generate ─────────────────────────────────────
        st.subheader("🎨 Step 3/4: AI 生成视频")
        with st.spinner("正在调用 Seedance 生成视频（约 60-90 秒）..."):
            from pipeline.generate import generate_video

            cfg_gen = {
                "seedance_api_key": seedance_key or config.get("seedance_api_key"),
                "generation": {"model": generation_model, "max_clip_duration": gen_duration},
            }

            gen_result = generate_video(analysis=analysis, config=cfg_gen)
            state["clips"] = gen_result.get("clips", [])

            if state["clips"]:
                st.success(f"生成了 {len(state['clips'])} 个视频片段")
                for clip_path in state["clips"]:
                    clip_path = Path(clip_path)
                    if clip_path.exists():
                        st.video(str(clip_path))
            else:
                st.info("生成任务已提交到 Seedance。如遇 400 错误，请检查模型配额或手动使用 prompts。")
                prompts_path = gen_result.get("project_dir")
                if prompts_path:
                    st.info(f"生成提示词已保存至: {prompts_path}")

        # ── Step 4: Postprocess ──────────────────────────────────
        if state["clips"]:
            st.subheader("✂️ Step 4/4: 后期合成")
            with st.spinner("正在合成、调色、添加音乐..."):
                from pipeline.postprocess import postprocess_video

                cfg_post = {"postprocess": {"add_music": False, "add_text": True}}

                final = postprocess_video(
                    project_dir=str(Path(state["clips"][0]).parent),
                    clips=state["clips"],
                    analysis=analysis,
                    config=cfg_post,
                )

                if final:
                    state["final_video"] = final
                    st.success(f"最终视频: {final.name}")
                    st.video(str(final))
                    with open(final, "rb") as f:
                        bytes_to_download_button(f.read(), final.name, "下载最终视频")

        # ── Summary ──────────────────────────────────────────────
        if state["final_video"]:
            st.divider()
            st.success("🎉 管线运行完成！")
            col1, col2, col3 = st.columns(3)
            col1.metric("原始视频", f"{state['download_path'].stat().st_size / 1e6:.1f} MB" if state["download_path"] else "-")
            col2.metric("分析镜头", len(analysis.get("shot_breakdown", [])))
            col3.metric("最终输出", f"{state['final_video'].stat().st_size / 1e6:.1f} MB")


with tab2:
    st.subheader("历史生成记录")

    gen_root = OUTPUT_DIR / "generated"
    if gen_root.is_dir():
        projects = sorted(
            [d for d in gen_root.iterdir() if d.is_dir()],
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        if projects:
            for proj in projects:
                finals = sorted(proj.glob("final_*.mp4"), reverse=True)
                analysis_files = list(Path("output/analysis").glob(f"{proj.name}_*.json"))

                with st.expander(f"{proj.name} — {len(finals)} 个成品 | {len(analysis_files)} 个分析"):
                    if analysis_files:
                        try:
                            with open(analysis_files[0], "r", encoding="utf-8") as f:
                                a = json.load(f)
                            st.caption(
                                f"主题: {a.get('subject_matter', 'N/A')} | "
                                f"色调: {a.get('emotional_tone', 'N/A')} | "
                                f"镜头: {len(a.get('shot_breakdown', []))} 个"
                            )
                        except Exception:
                            pass

                    for fv in finals:
                        col_a, col_b = st.columns([3, 1])
                        with col_a:
                            st.video(str(fv))
                        with col_b:
                            st.caption(f"{fv.stat().st_size / 1e6:.1f} MB")
                            with open(fv, "rb") as f:
                                bytes_to_download_button(f.read(), fv.name, "下载")
        else:
            st.info("暂无生成记录。运行管线后这里会显示历史成品。")
    else:
        st.info("暂无生成记录")
