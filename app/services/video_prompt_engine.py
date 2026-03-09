"""
Enterprise Video Prompt Engineering System v3.0
Optimized for CogVideoX with intelligent duration-based prompt generation
"""

from enum import Enum
from typing import Dict, Tuple
import re


class VideoDuration(Enum):
    """Duration tiers with optimal parameters for CogVideoX"""
    MICRO = {"range": "2-4s", "words": (20, 35), "frames": 13, "steps": 15}
    SHORT = {"range": "5-8s", "words": (36, 55), "frames": 13, "steps": 18}
    MEDIUM = {"range": "9-15s", "words": (56, 80), "frames": 13, "steps": 20}


class PromptAnalyzer:
    """Analyzes user requests and determines optimal video parameters"""
    
    PLATFORM_CAPS = {
        "instagram": "SHORT", "tiktok": "SHORT", "reel": "SHORT",
        "youtube": "MEDIUM", "shorts": "MEDIUM",
        "logo": "MICRO", "intro": "MICRO", "product": "MICRO"
    }
    
    @staticmethod
    def analyze(user_query: str) -> Dict:
        """
        Analyze complexity and return optimal duration tier
        
        Returns:
            {
                "tier": "MICRO|SHORT|MEDIUM",
                "score": int,
                "reasoning": str,
                "word_range": tuple,
                "frames": int,
                "steps": int
            }
        """
        query_lower = user_query.lower()
        score = 0
        breakdown = {}
        
        # Subject complexity
        subject_keywords = ["person", "character", "people", "man", "woman", "child"]
        subject_count = sum(1 for kw in subject_keywords if kw in query_lower)
        breakdown["subjects"] = 1 if subject_count == 1 else 2 if subject_count > 1 else 1
        score += breakdown["subjects"]
        
        # Location complexity
        location_keywords = ["room", "street", "beach", "forest", "city", "mountain"]
        location_count = sum(1 for kw in location_keywords if kw in query_lower)
        breakdown["locations"] = 1 if location_count <= 1 else 2
        score += breakdown["locations"]
        
        # Action complexity
        action_keywords = ["walk", "run", "jump", "dance", "transform", "change", "move"]
        action_count = sum(1 for kw in action_keywords if kw in query_lower)
        breakdown["actions"] = 1 if action_count <= 1 else 3
        score += breakdown["actions"]
        
        # Narrative depth
        narrative_keywords = ["story", "journey", "arc", "emotional", "dramatic"]
        has_narrative = any(kw in query_lower for kw in narrative_keywords)
        breakdown["narrative"] = 2 if has_narrative else 0
        score += breakdown["narrative"]
        
        # Platform override
        platform_detected = None
        for platform, cap in PromptAnalyzer.PLATFORM_CAPS.items():
            if platform in query_lower:
                platform_detected = cap
                break
        
        # Determine tier
        if platform_detected:
            tier = platform_detected
            reasoning = f"Platform-optimized for {platform_detected}"
        elif score <= 3:
            tier = "MICRO"
            reasoning = "Simple single-action scene"
        elif score <= 6:
            tier = "SHORT"
            reasoning = "Moderate complexity with clear action"
        else:
            tier = "MEDIUM"
            reasoning = "Complex scene with narrative elements"
        
        duration_config = VideoDuration[tier].value
        
        return {
            "tier": tier,
            "score": score,
            "breakdown": breakdown,
            "platform": platform_detected,
            "reasoning": reasoning,
            "word_range": duration_config["words"],
            "frames": duration_config["frames"],
            "steps": duration_config["steps"],
            "time_range": duration_config["range"]
        }


class PromptOptimizer:
    """Optimizes prompts for CogVideoX based on duration tier"""
    
    MICRO_TEMPLATE = """
{subject} {action}. {camera} {lighting}. {style}.
""".strip()
    
    SHORT_TEMPLATE = """
{subject} in {environment}. {action_sequence}. {camera} with {lighting}. {style}.
""".strip()
    
    MEDIUM_TEMPLATE = """
{subject} in {environment} during {time}. {action_start}, then {action_develop}. {camera_movement} capturing {visual_focus}. {lighting} with {color_palette}. {cinematic_style}.
""".strip()
    
    @staticmethod
    def optimize(user_query: str, analysis: Dict) -> str:
        """
        Generate optimized prompt based on analysis
        
        Args:
            user_query: Raw user input
            analysis: Output from PromptAnalyzer.analyze()
            
        Returns:
            Optimized prompt string for CogVideoX
        """
        tier = analysis["tier"]
        word_min, word_max = analysis["word_range"]
        
        # Clean and enhance the user query
        enhanced = PromptOptimizer._enhance_query(user_query, tier)
        
        # Ensure word count compliance
        words = enhanced.split()
        if len(words) > word_max:
            enhanced = " ".join(words[:word_max])
        elif len(words) < word_min:
            enhanced = PromptOptimizer._expand_query(enhanced, word_min - len(words))
        
        return enhanced.strip()
    
    @staticmethod
    def _enhance_query(query: str, tier: str) -> str:
        """Add cinematic enhancements based on tier"""
        
        # Remove filler words
        query = re.sub(r'\b(beautiful|stunning|amazing|incredible)\b', '', query, flags=re.IGNORECASE)
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Add cinematic quality baseline
        base_enhancement = "film photography, 35mm, professional cinematography"
        
        # Add tier-specific enhancements
        if tier == "MICRO":
            if "camera" not in query.lower():
                query += ". Static camera, centered composition"
            if "light" not in query.lower():
                query += ", soft natural lighting"
            query += f", {base_enhancement}"
        
        elif tier == "SHORT":
            if "camera" not in query.lower():
                query += ". Smooth camera movement, tracking shot"
            if not any(word in query.lower() for word in ["light", "sun", "shadow"]):
                query += ", cinematic lighting, natural shadows"
            query += f", {base_enhancement}, realistic motion"
        
        elif tier == "MEDIUM":
            if "camera" not in query.lower():
                query += ". Dynamic camera following action, professional framing"
            if not any(word in query.lower() for word in ["color", "tone", "palette"]):
                query += ", rich color grading, film-like colors"
            if "depth" not in query.lower():
                query += ", shallow depth of field, bokeh background"
            query += f", {base_enhancement}, high production value, realistic motion blur"
        
        return query
    
    @staticmethod
    def _expand_query(query: str, words_needed: int) -> str:
        """Expand query to meet minimum word count"""
        expansions = [
            "with detailed textures",
            "professional cinematography",
            "high production value",
            "smooth motion",
            "sharp focus"
        ]
        
        for expansion in expansions[:words_needed // 2]:
            query += f", {expansion}"
        
        return query


class VideoPromptEngine:
    """Main interface for video prompt engineering"""
    
    @staticmethod
    def process(user_query: str) -> Tuple[str, Dict]:
        """
        Complete pipeline: analyze → optimize → return
        
        Args:
            user_query: Raw user request
            
        Returns:
            (optimized_prompt, analysis_metadata)
        """
        analysis = PromptAnalyzer.analyze(user_query)
        optimized_prompt = PromptOptimizer.optimize(user_query, analysis)
        
        return optimized_prompt, analysis
    
    @staticmethod
    def format_analysis(analysis: Dict) -> str:
        """Format analysis for logging/display"""
        return f"""
============================================
  VIDEO PROMPT ANALYSIS
============================================
Duration Tier:    {analysis['tier']} ({analysis['time_range']})
Complexity Score: {analysis['score']}/15
Word Target:      {analysis['word_range'][0]}-{analysis['word_range'][1]} words
Frames:           {analysis['frames']}
Steps:            {analysis['steps']}
Reasoning:        {analysis['reasoning']}

Breakdown:
  - Subjects:     {analysis['breakdown']['subjects']} pts
  - Locations:    {analysis['breakdown']['locations']} pts
  - Actions:      {analysis['breakdown']['actions']} pts
  - Narrative:    {analysis['breakdown']['narrative']} pts
============================================
        """.strip()
