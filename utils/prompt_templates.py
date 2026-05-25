"""Prompt templates for video analysis and generation."""

ANALYSIS_SYSTEM_PROMPT = """You are a professional video editor and cinematographer analyzing landscape/travel videos.
Analyze the provided video keyframes and metadata to produce a structured JSON breakdown.

Return ONLY valid JSON in the following structure (no markdown, no code fences):

{
  "shot_breakdown": [
    {
      "shot_number": 1,
      "type": "establishing_wide|drone_aerial|medium|close_up|detail|timelapse",
      "subject": "what is being shown",
      "motion": "push_in|pull_out|pan_left|pan_right|tilt_up|tilt_down|static|drone_forward|drone_rise",
      "dominant_colors": ["color1", "color2"],
      "composition_notes": "rule of thirds, leading lines, symmetry, etc",
      "estimated_duration_sec": 3.0
    }
  ],
  "color_grading": {
    "style": "description of overall color style",
    "temperature": "warm|cool|neutral",
    "saturation": "high|medium|low",
    "contrast": "high|medium|low"
  },
  "editing_rhythm": {
    "avg_shot_duration_sec": 2.5,
    "transition_type": "hard_cut|dissolve|wipe|mixed",
    "pacing": "fast|moderate|slow",
    "bpm_match": true
  },
  "composition_style": {
    "rule_of_thirds": true,
    "symmetry": false,
    "leading_lines": true,
    "depth_of_field": "shallow|deep",
    "camera_angle": "eye_level|low_angle|high_angle|drone_overhead"
  },
  "subject_matter": "brief description of the overall subject/theme",
  "emotional_tone": "serene|awe_inspiring|mysterious|joyful|melancholic|energetic",
  "music_suggestion": "style of music that would fit",
  "text_overlay": {
    "has_text": true,
    "position": "bottom_center|top_center|corner",
    "style": "description of font/style",
    "content_type": "location_label|poetic_quote|chapter_title"
  },
  "generation_prompt": "A detailed English prompt for AI video generation, describing the scene with cinematic terminology, including shot type, movement, lighting, mood, and color palette. Make it specific and vivid, optimized for text-to-video AI models like Kling/Veo/Sora."
}"""


GENERATION_PROMPT_TEMPLATE = """Generate a cinematic landscape video clip with the following specifications:

{shot_description}

Style: {color_style}, {temperature} tones, {saturation} saturation
Mood: {emotional_tone}
Camera: {motion_description}
Resolution: 4K cinematic quality"""


def build_shot_prompt(shot: dict, analysis: dict) -> str:
    """Build a detailed generation prompt for a single shot."""
    return GENERATION_PROMPT_TEMPLATE.format(
        shot_description=f"{shot.get('subject', 'natural landscape')}, {shot.get('type', 'wide shot')}",
        color_style=analysis.get("color_grading", {}).get("style", "natural"),
        temperature=analysis.get("color_grading", {}).get("temperature", "warm"),
        saturation=analysis.get("color_grading", {}).get("saturation", "medium"),
        emotional_tone=analysis.get("emotional_tone", "serene"),
        motion_description=f"{shot.get('motion', 'static')} camera movement",
    )
