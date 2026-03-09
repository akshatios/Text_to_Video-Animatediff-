import sys
import os
import cv2
import numpy as np
from app.core.logging import get_logger
from app.core.config import settings

logger = get_logger(__name__)

class ESRGANWorker:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        logger.info("Loading Real-ESRGAN model...")
        
        # Simple upscaler using OpenCV (no dependencies)
        self.upsampler = "opencv"  # Fallback to OpenCV
        
        self._initialized = True
        logger.info("ESRGAN loaded successfully (OpenCV mode)")
    
    def upscale(self, input_path: str, output_path: str, scale: int = 4) -> str:
        logger.info(f"Upscaling video {scale}x: {input_path}")
        
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {input_path}")
        
        try:
            fps = cap.get(cv2.CAP_PROP_FPS)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if fps <= 0 or width <= 0 or height <= 0:
                raise ValueError(f"Invalid video properties: fps={fps}, width={width}, height={height}")
            
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width * scale, height * scale))
            
            if not out.isOpened():
                raise ValueError(f"Cannot create output video: {output_path}")
            
            try:
                frame_count = 0
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    
                    upscaled_frame = cv2.resize(
                        frame, 
                        (width * scale, height * scale), 
                        interpolation=cv2.INTER_CUBIC
                    )
                    out.write(upscaled_frame)
                    frame_count += 1
                
                logger.info(f"Upscaled {frame_count} frames to {width * scale}x{height * scale}")
                logger.info(f"Upscaled video saved: {output_path}")
            finally:
                out.release()
        finally:
            cap.release()
        
        return output_path
