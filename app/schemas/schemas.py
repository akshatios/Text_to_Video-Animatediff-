from pydantic import BaseModel
from typing import Optional


class PipelineConfig(BaseModel):
    model: str = "animatediff"  # "animatediff"
    interpolate: bool = False  # Use RIFE
    upscale: bool = False  # Use Real-ESRGAN
    long_video: bool = False  # Sliding window for 60s
    duration_sec: int = 60  # Duration for long video


class VideoGenerateRequest(BaseModel):
    query: str
    pipeline_config: Optional[PipelineConfig] = None


class VideoGenerateResponse(BaseModel):
    video_path: str
    prompt: str