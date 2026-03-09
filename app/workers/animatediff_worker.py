import torch
import os
import asyncio
import numpy as np
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
from diffusers import AnimateDiffPipeline, MotionAdapter, DDIMScheduler
from diffusers.utils import export_to_video
from moviepy.editor import ImageSequenceClip
from app.core.logging import get_logger
from app.core.config import settings
from app.services.video_prompt_engine import VideoPromptEngine
from app.utils.process_tracker import tracker

logger = get_logger(__name__)
_executor = ThreadPoolExecutor(max_workers=1)

class AnimateDiffWorker:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, use_lora=False):
        if self._initialized:
            return
        self.use_lora = use_lora
        logger.info("Loading AnimateDiff model...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {self.device}")
        
        adapter_path = os.path.join(settings.MODELS_CACHE_PATH, "motion_adapter")
        self.lora_path = os.path.join(settings.MODELS_CACHE_PATH, "AnimateDiff_lora", "final")
        
        if self.device == "cuda":
            # GPU mode - optimized for 4GB VRAM
            adapter = MotionAdapter.from_pretrained(adapter_path, torch_dtype=torch.float16)
            self.pipe = AnimateDiffPipeline.from_pretrained(
                "emilianJR/epiCRealism",
                motion_adapter=adapter,
                torch_dtype=torch.float16
            )
            self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
            
            # Load LoRA BEFORE enabling offloading (to avoid hook conflicts)
            if use_lora and os.path.exists(self.lora_path):
                logger.info(f"🔧 Loading LoRA weights from {self.lora_path}...")
                try:
                    from peft import PeftModel
                    self.pipe.unet = PeftModel.from_pretrained(self.pipe.unet, self.lora_path)
                    logger.info("✅ LoRA weights loaded successfully")
                except Exception as e:
                    logger.warning(f"⚠️ Could not load LoRA weights: {e}")
            
            # Enable optimizations AFTER LoRA loading
            self.pipe.enable_model_cpu_offload()
            self.pipe.vae.enable_slicing()
        else:
            # CPU mode
            adapter = MotionAdapter.from_pretrained(adapter_path, torch_dtype=torch.float32)
            self.pipe = AnimateDiffPipeline.from_pretrained(
                "SG161222/Realistic_Vision_V5.1_noVAE",
                motion_adapter=adapter,
                torch_dtype=torch.float32
            )
            self.pipe.scheduler = DDIMScheduler.from_config(self.pipe.scheduler.config)
            self.pipe.to("cpu")
        
        self._initialized = True
        logger.info(f"✅ AnimateDiff loaded on {self.device}")
    
    async def generate(self, prompt: str, output_path: str, job_id: str = None, 
                      optimize_prompt: bool = True, seed: int = -1, 
                      consistency_boost: bool = True) -> str:
        """Generate video with consistency improvements"""
        # Optimize prompt if requested
        original_prompt = prompt
        if optimize_prompt:
            optimized_prompt, analysis = VideoPromptEngine.process(prompt)
            logger.info("\n" + VideoPromptEngine.format_analysis(analysis))
            logger.info(f"\n📝 Original: {original_prompt}")
            logger.info(f"✨ Optimized: {optimized_prompt}\n")
            prompt = optimized_prompt
            num_frames = min(analysis['frames'], 16)  # AnimateDiff max 16
            num_steps = analysis['steps']
        else:
            num_frames = 16
            num_steps = 25
        
        # Consistency boost: use fixed seed
        if consistency_boost and seed == -1:
            seed = 42
            logger.info("🎯 Consistency mode: Using fixed seed")
        
        logger.info(f"Generating AnimateDiff video: {prompt}")
        
        loop = asyncio.get_event_loop()
        frames = await loop.run_in_executor(
            _executor,
            self._generate_sync,
            prompt,
            num_frames,
            num_steps,
            seed,
            consistency_boost
        )
        
        export_to_video(frames, output_path, fps=8)
        logger.info(f"AnimateDiff video saved: {output_path}")
        
        return output_path
    
    def _generate_sync(self, prompt: str, num_frames: int, num_steps: int, seed: int, consistency_boost: bool):
        """Synchronous generation for thread executor"""
        generator = None
        if seed != -1:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        
        frames = self.pipe(
            prompt=prompt,
            num_frames=num_frames,
            guidance_scale=8.5 if consistency_boost else 7.5,  # Higher for consistency
            num_inference_steps=num_steps,
            generator=generator
        ).frames[0]
        return frames
    
    async def generate_long(self, prompt: str, output_path: str, duration_sec: int = 60, 
                           job_id: str = None, optimize_prompt: bool = True) -> str:
        """Generate long video using sliding window technique"""
        if optimize_prompt:
            optimized_prompt, analysis = VideoPromptEngine.process(prompt)
            logger.info(f"✨ Optimized: {optimized_prompt}")
            prompt = optimized_prompt
        
        logger.info(f"🎬 Generating {duration_sec}s video with sliding window")
        
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            _executor,
            self._generate_long_sync,
            prompt,
            output_path,
            duration_sec,
            job_id
        )
        
        return output_path
    
    def _generate_long_sync(self, prompt: str, output_path: str, duration_sec: int, job_id: str):
        """Sliding window generation with improved consistency"""
        fps = 8
        frames_per_clip = 16
        overlap = 8  # Increased overlap for smoother transitions
        total_frames = duration_sec * fps
        
        generated_frames = []
        init_image = None
        clip_num = 0
        
        # Fixed seed for consistency
        generator = torch.Generator(device=self.device).manual_seed(42)
        
        while len(generated_frames) < total_frames:
            if job_id:
                tracker.log_step(job_id, f"Generating clip {clip_num} | {len(generated_frames)}/{total_frames} frames", status="generating")
            
            logger.info(f"🎬 Clip {clip_num} | Frames: {len(generated_frames)}/{total_frames}")
            
            result = self.pipe(
                prompt=prompt,
                num_frames=frames_per_clip,
                image=init_image,
                guidance_scale=8.5,  # Increased for better prompt adherence
                num_inference_steps=35,  # More steps for quality
                generator=generator  # Fixed seed for consistency
            )
            
            frames = result.frames[0]
            
            # Improved blending with smoother transition
            if generated_frames and overlap > 0:
                for j in range(overlap):
                    # Smooth cosine interpolation instead of linear
                    alpha = (1 - np.cos(np.pi * (j + 1) / (overlap + 1))) / 2
                    f1 = np.array(generated_frames[-overlap + j]).astype(np.float32)
                    f2 = np.array(frames[j]).astype(np.float32)
                    blended = (1 - alpha) * f1 + alpha * f2
                    generated_frames[-overlap + j] = Image.fromarray(blended.astype(np.uint8))
                
                frames = frames[overlap:]
            
            generated_frames.extend(frames)
            
            # Use middle frame as init for better consistency
            init_image = generated_frames[-overlap // 2] if len(generated_frames) >= overlap else generated_frames[-1]
            clip_num += 1
        
        generated_frames = generated_frames[:total_frames]
        
        # Save video with better encoding
        clip = ImageSequenceClip([np.array(f) for f in generated_frames], fps=fps)
        clip.write_videofile(
            output_path, 
            codec="libx264",
            bitrate="5000k",  # Higher bitrate for quality
            preset="slow",  # Better compression
            logger=None
        )
        
        logger.info(f"✅ {duration_sec}s video saved: {output_path}")
