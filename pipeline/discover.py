"""Step 1: Discover trending landscape videos from Douyin.

Multi-channel discovery:
1. UAPIS hotboard (trending topics, broad keyword filtering)
2. Generates Douyin search URLs for manual browsing
3. Accepts direct video URL input
"""

import json
import logging
from pathlib import Path

from utils.api_clients import UAPISClient

logger = logging.getLogger(__name__)

# Broad landscape/nature keywords for hotboard filtering
SCENIC_KEYWORDS = [
    "山", "海", "湖", "日", "花", "雪", "草原", "沙漠", "川", "岛",
    "旅", "游", "景", "园", "林", "江", "河", "瀑布", "峡谷", "古镇",
    "寺", "庙", "塔", "桥", "谷", "峰", "洞", "湾", "滩", "霞",
    "云海", "日出", "日落", "星空", "极光", "枫叶", "樱花", "雾凇",
    "油菜花", "荷花", "红树林", "丹霞", "喀斯特", "冰川",
]

# Keywords to exclude (accidents, politics, crime, etc.)
EXCLUDE_KEYWORDS = [
    "爆炸", "事故", "死亡", "失联", "火灾", "地震", "战争",
    "冲突", "犯罪", "法院", "政策", "贪", "腐", "枪", "杀",
    "伤", "病", "确诊", "疫情", "洪水", "泥石流", "台风",
    "抗议", "示威", "制裁", "弹劾", "中超", "比", "赛",
    "球", "队", "联", "协", "选", "投票", "发布会",
]

# Popular scenic Douyin search queries (generates clickable search URLs)
SCENIC_SEARCH_QUERIES = [
    "治愈风景", "航拍中国", "最美日落", "云海日出",
    "旅行打卡", "自然风光", "川西自驾", "新疆旅游",
    "西藏风光", "云南风景", "桂林山水", "黄山云海",
    "海边日落", "星空摄影", "秋色", "雪景航拍",
    "花海", "草原风光", "江南古镇", "海岛旅行",
]

OUTPUT_DIR = Path("output")


def _is_scenic(title: str) -> bool:
    """Check if a video title is scenic/nature related (not news/accidents/sports)."""
    if any(w in title for w in EXCLUDE_KEYWORDS):
        return False
    # Multi-char keywords are more specific; require at least one match
    multi_char = ["云海", "日出", "日落", "星空", "极光", "枫叶", "樱花", "雾凇",
                  "油菜花", "荷花", "红树林", "丹霞", "喀斯特", "冰川", "草原",
                  "沙漠", "瀑布", "峡谷", "古镇"]
    if any(kw in title for kw in multi_char):
        return True
    # Single-char keywords require at least 2 matches to reduce false positives
    single_char = ["山", "海", "湖", "花", "雪", "川", "岛", "林", "江", "河",
                   "谷", "峰", "洞", "湾", "滩", "霞", "旅", "游", "景", "园"]
    matches = sum(1 for kw in single_char if kw in title)
    return matches >= 2


def _parse_hot_value(val) -> int:
    """Parse hot_value to integer."""
    if isinstance(val, (int, float)):
        return int(val)
    if not val:
        return 0
    try:
        return int(str(val).replace(",", ""))
    except (ValueError, TypeError):
        return 0


def discover_from_hotboard(config: dict = None) -> list[dict]:
    """Discover scenic videos from Douyin hotboard."""
    uapis = UAPISClient()
    results = []

    hot_items = uapis.get_hotboard("douyin")
    logger.info("Douyin hotboard: %d items", len(hot_items))

    for item in hot_items:
        title = item.get("title", "")
        if _is_scenic(title):
            results.append({
                "id": str(item.get("index", "")),
                "title": title,
                "url": item.get("url", ""),
                "hot_value": _parse_hot_value(item.get("hot_value", 0)),
                "platform": "douyin",
                "source": "hotboard",
                "cover": item.get("extra", {}).get("cover", ""),
            })

    logger.info("Filtered %d scenic videos from hotboard", len(results))
    return results


def generate_search_urls() -> list[dict]:
    """Generate Douyin search URLs for scenic queries.

    These URLs can be opened in a browser to manually find videos,
    then the video URL can be passed to the pipeline for analysis.
    """
    results = []
    for query in SCENIC_SEARCH_QUERIES:
        import urllib.parse
        encoded = urllib.parse.quote(query)
        url = f"https://www.douyin.com/search/{encoded}?type=general"
        results.append({
            "id": f"search_{query}",
            "title": query,
            "url": url,
            "hot_value": 0,
            "platform": "douyin",
            "source": "search_url",
        })
    return results


def discover_videos(
    keywords: list[str] = None,
    count: int = 5,
    min_likes: int = 0,
    config: dict = None,
    include_search_urls: bool = True,
) -> list[dict]:
    """Discover scenic videos from Douyin.

    Returns:
        List of video info dicts. May include search URLs for manual browsing.
    """
    if config is None:
        config = {}

    cfg = config.get("discovery", {})
    effective_count = cfg.get("max_per_keyword", count) if count == 5 else count
    threshold = cfg.get("min_likes", min_likes) if min_likes == 0 else min_likes

    results = []

    # Channel 1: Douyin hotboard
    try:
        results.extend(discover_from_hotboard(config))
    except Exception as e:
        logger.warning("Hotboard failed: %s", e)

    # Channel 2: Generate search URLs for manual browsing
    if include_search_urls:
        results.extend(generate_search_urls())

    # Deduplicate by URL
    seen = set()
    unique = []
    search_urls = []
    for r in results:
        key = r.get("url") or r.get("id")
        if key and key not in seen:
            seen.add(key)
            if r.get("source") == "search_url":
                search_urls.append(r)
            else:
                unique.append(r)

    # Filter and sort hotboard results
    unique = [r for r in unique if r.get("hot_value", 0) >= threshold]
    unique.sort(key=lambda x: x.get("hot_value", 0), reverse=True)
    unique = unique[:effective_count]

    # Add search URLs as suggestions (always include, they're not real videos)
    unique.extend(search_urls)

    # Save results
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_DIR / "discovery_results.json", "w", encoding="utf-8") as f:
        json.dump(unique, f, ensure_ascii=False, indent=2)

    logger.info("Returning %d items (%d hotboard + %d search URLs)",
                len(unique), len(unique) - len(search_urls), len(search_urls))
    return unique
