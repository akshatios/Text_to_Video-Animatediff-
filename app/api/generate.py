from fastapi import APIRouter, HTTPException
from app.schemas.schemas import VideoGenerateRequest, VideoGenerateResponse
from app.orchestrator.pipeline_router import PipelineRouter
from app.services.video_prompt_engine import VideoPromptEngine
from app.utils.id_generator import generate_id
from app.core.logging import get_logger

router = APIRouter()
pipeline_router = PipelineRouter()
logger = get_logger(__name__)


@router.post("/generate-video", response_model=VideoGenerateResponse)
async def generate_video(request: VideoGenerateRequest):
    try:
        pipeline_config = request.pipeline_config.dict() if request.pipeline_config else {
            "model": "animatediff", "interpolate": False, "upscale": False,
            "long_video": False, "duration_sec": 60
        }
    
        # Optimize prompt
        optimized_prompt, analysis = VideoPromptEngine.process(request.query)
        logger.info(f"Original: {request.query}")
        logger.info(f"Optimized: {optimized_prompt}")
        logger.info(f"Tier: {analysis['tier']} | Score: {analysis['score']}")

        # Generate video directly
        job_id = generate_id()
        video_path = await pipeline_router.route(job_id, optimized_prompt, pipeline_config)

        return VideoGenerateResponse(video_path=video_path, prompt=optimized_prompt)
    except Exception as e:
        logger.error(f"Generation failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))