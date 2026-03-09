from app.workers.animatediff_worker import AnimateDiffWorker
from app.workers.rife_worker import RIFEWorker
from app.workers.esrgan_worker import ESRGANWorker
from app.storage.temp_storage import TempStorage
from app.core.logging import get_logger
from app.utils.process_tracker import tracker
import os

logger = get_logger(__name__)

# Supported models and their worker classes
SUPPORTED_MODELS = {
    "animatediff": AnimateDiffWorker,
}

# Models that support long video generation via generate_long()
LONG_VIDEO_MODELS = {"animatediff"}


class VideoPipeline:
    def __init__(self):
        self._workers = {}  # Lazy-loaded worker cache
        self._rife = None
        self._esrgan = None
        self.storage = TempStorage()
    
    def _get_worker(self, model: str):
        """Lazy-load and cache a worker by model name."""
        if model not in SUPPORTED_MODELS:
            raise ValueError(f"Unsupported model '{model}'. Choose from: {list(SUPPORTED_MODELS.keys())}")
        if model not in self._workers:
            logger.info(f"Lazy loading {model} worker...")
            self._workers[model] = SUPPORTED_MODELS[model]()
        return self._workers[model]
    
    @property
    def rife(self):
        if self._rife is None:
            logger.info("Lazy loading RIFE...")
            self._rife = RIFEWorker()
        return self._rife
    
    @property
    def esrgan(self):
        if self._esrgan is None:
            logger.info("Lazy loading ESRGAN...")
            self._esrgan = ESRGANWorker()
        return self._esrgan
    
    async def execute(self, job_id: str, prompt: str, model: str = "animatediff",
                     interpolate: bool = False, upscale: bool = False, 
                     long_video: bool = False, duration_sec: int = 60) -> str:
        logger.info(f"Executing pipeline for job {job_id} with model={model}")
        tracker.log_step(job_id, "video_pipeline.py - Pipeline Execution Started", status=f"executing | model={model}")
        
        # Step 1: Generate base video
        base_path = self.storage.get_temp_path(f"{job_id}_base")
        worker = self._get_worker(model)
        
        if long_video and model in LONG_VIDEO_MODELS:
            tracker.log_step(job_id, f"video_pipeline.py - Generating {duration_sec}s Long {model} Video", file_path=base_path, status="generating")
            video_path = await worker.generate_long(prompt, base_path, duration_sec, job_id)
            tracker.log_step(job_id, f"video_pipeline.py - Long {model} Video Completed", file_path=video_path, status="generated")
        else:
            tracker.log_step(job_id, f"video_pipeline.py - Calling {model} Worker", file_path=base_path, status="generating")
            video_path = await worker.generate(prompt, base_path, job_id)
            tracker.log_step(job_id, f"video_pipeline.py - {model} Completed", file_path=video_path, status="generated")
        
        # Step 2: Interpolate frames (optional)
        if interpolate:
            interp_path = self.storage.get_temp_path(f"{job_id}_interp")
            tracker.log_step(job_id, "video_pipeline.py - Calling RIFE Worker", file_path=interp_path, status="interpolating")
            video_path = self.rife.interpolate(video_path, interp_path, multiplier=2)
            tracker.log_step(job_id, "video_pipeline.py - RIFE Completed", file_path=video_path, status="interpolated")
        
        # Step 3: Upscale (optional)
        if upscale:
            upscale_path = self.storage.get_temp_path(f"{job_id}_upscale")
            tracker.log_step(job_id, "video_pipeline.py - Calling ESRGAN Worker", file_path=upscale_path, status="upscaling")
            video_path = self.esrgan.upscale(video_path, upscale_path)
            tracker.log_step(job_id, "video_pipeline.py - ESRGAN Completed", file_path=video_path, status="upscaled")
        
        # Final output
        final_path = self.storage.get_temp_path(job_id)
        if video_path != final_path:
            os.rename(video_path, final_path)
        
        tracker.log_step(job_id, "video_pipeline.py - Pipeline Completed", file_path=final_path, status="done")
        return final_path
