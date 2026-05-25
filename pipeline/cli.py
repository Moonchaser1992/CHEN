"""CLI entry point — orchestrates the full pipeline."""

import logging
from pathlib import Path

import click
import yaml
from rich.console import Console
from rich.logging import RichHandler

from pipeline.discover import discover_videos
from pipeline.download import download_video
from pipeline.analyze import analyze_video
from pipeline.generate import generate_video
from pipeline.postprocess import postprocess_video

console = Console()
logger = logging.getLogger(__name__)


def load_config(config_path: str = "config.yaml") -> dict:
    """Load YAML configuration file."""
    path = Path(config_path)
    if not path.exists():
        console.print(
            f"[yellow]Config file {config_path} not found. "
            f"Copy config.yaml.example to config.yaml and fill in your API keys.[/yellow]"
        )
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@click.group()
@click.option("--config", "-c", default="config.yaml", help="Path to config YAML")
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging")
@click.pass_context
def cli(ctx, config, verbose):
    """AI Video Pipeline - discover, analyze, and generate videos."""
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(message)s",
        handlers=[RichHandler(rich_tracebacks=True, console=console)],
    )
    ctx.ensure_object(dict)
    ctx.obj["config"] = load_config(config)


@cli.command()
@click.option("--keyword", "-k", default="治愈风景", help="Search keyword")
@click.option("--count", "-n", default=5, help="Number of videos to discover")
@click.option("--min-likes", default=1000, help="Minimum likes threshold")
@click.pass_context
def discover(ctx, keyword, count, min_likes):
    """Step 1: Find trending landscape videos from Douyin."""
    config = ctx.obj["config"]
    results = discover_videos(
        keywords=[keyword],
        count=count,
        min_likes=min_likes,
        config=config,
    )
    for r in results:
        console.print(f"[green]✓[/green] {r['title'][:50]} | ❤️ {r.get('likes', 'N/A')}")


@cli.command()
@click.option("--url", help="Video URL to download")
@click.option("--video-id", help="Video ID to download")
@click.pass_context
def download(ctx, url, video_id):
    """Step 2: Download a video without watermark."""
    config = ctx.obj["config"]
    path = download_video(url=url, video_id=video_id, config=config)
    console.print(f"[green]✓[/green] Downloaded to: {path}")


@cli.command()
@click.option("--video-path", required=True, help="Path to downloaded video file")
@click.pass_context
def analyze(ctx, video_path):
    """Step 3: Analyze video structure using Claude Vision."""
    config = ctx.obj["config"]
    report = analyze_video(video_path=video_path, config=config)
    dest = Path("output/analysis") / f"{Path(video_path).stem}_analysis.json"
    console.print(f"[green]✓[/green] Analysis saved to: {dest}")
    console.print(f"  Shots: {len(report.get('shot_breakdown', []))}")
    console.print(f"  Tone: {report.get('emotional_tone', 'N/A')}")
    console.print(f"  Prompt: {report.get('generation_prompt', 'N/A')[:80]}...")


@cli.command()
@click.option("--analysis", "-a", "analysis_path", required=True, help="Path to analysis JSON")
@click.pass_context
def generate(ctx, analysis_path):
    """Step 4: Generate AI video based on analysis."""
    config = ctx.obj["config"]
    result = generate_video(analysis_path=analysis_path, config=config)
    console.print(f"[green]✓[/green] Generated video: {result}")


@cli.command()
@click.option("--project-dir", required=True, help="Directory containing generated clips and analysis")
@click.pass_context
def postprocess(ctx, project_dir):
    """Step 5: Post-process — combine clips, add music, text, color grade."""
    config = ctx.obj["config"]
    output = postprocess_video(project_dir=project_dir, config=config)
    console.print(f"[green]✓[/green] Final video: {output}")


@cli.command()
@click.option("--keyword", "-k", default="治愈风景", help="Search keyword")
@click.option("--count", "-n", default=3, help="Number of videos")
@click.option("--min-likes", default=1000, help="Minimum likes")
@click.pass_context
def run(ctx, keyword, count, min_likes):
    """Run the full pipeline: discover → download → analyze → generate → postprocess."""
    config = ctx.obj["config"]

    console.print(f"[bold blue]== Step 1: Discovering '{keyword}' videos ==[/bold blue]")
    results = discover_videos(keywords=[keyword], count=count, min_likes=min_likes, config=config)
    if not results:
        console.print("[red]No videos found.[/red]")
        return
    console.print(f"  Found {len(results)} videos")

    for i, video in enumerate(results, 1):
        console.print(f"\n[bold blue]== Processing video {i}/{len(results)} ==[/bold blue]")

        console.print("  [bold]Step 2: Downloading...[/bold]")
        video_path = download_video(url=video.get("url"), video_id=video.get("id"), config=config)
        if not video_path:
            console.print("  [red]Download failed, skipping.[/red]")
            continue
        console.print(f"  Downloaded: {video_path}")

        console.print("  [bold]Step 3: Analyzing...[/bold]")
        report = analyze_video(video_path=str(video_path), config=config)

        console.print("  [bold]Step 4: Generating...[/bold]")
        gen_result = generate_video(analysis=report, config=config)

        console.print("  [bold]Step 5: Post-processing...[/bold]")
        final = postprocess_video(clips=gen_result, analysis=report, config=config)
        console.print(f"  [green]✓ Done: {final}[/green]")

    console.print(f"\n[bold green]Pipeline complete! Check output/generated/[/bold green]")


if __name__ == "__main__":
    cli()
