from app.pipelines.video_pipeline import VideoPipeline
from app.core.logging import get_logger
from app.utils.process_tracker import tracker

logger = get_logger(__name__)

class PipelineRouter:
    def __init__(self):
        self.video_pipeline = VideoPipeline()
    
    async def route(self, job_id: str, prompt: str, pipeline_config: dict) -> str:
        """
        Route to appropriate pipeline based on config
        
        pipeline_config:
        - model: "animatediff"
        - interpolate: bool (use RIFE)
        - upscale: bool (use Real-ESRGAN)
        - long_video: bool (sliding window)
        - duration_sec: int (video duration)
        """
        logger.info(f"Routing job {job_id} with config: {pipeline_config}")
        tracker.log_step(job_id, "pipeline_router.py - Routing Started", status=f"config={pipeline_config}")
        
        model = pipeline_config.get("model", "animatediff")
        interpolate = pipeline_config.get("interpolate", False)
        upscale = pipeline_config.get("upscale", False)
        long_video = pipeline_config.get("long_video", False)
        duration_sec = pipeline_config.get("duration_sec", 60)
        
        tracker.log_step(job_id, "pipeline_router.py - Calling VideoPipeline", 
                        status=f"model={model} | long={long_video} | duration={duration_sec}s")
        
        return await self.video_pipeline.execute(
            job_id, 
            prompt, 
            model=model,
            interpolate=interpolate,
            upscale=upscale,
            long_video=long_video,
            duration_sec=duration_sec
        )
