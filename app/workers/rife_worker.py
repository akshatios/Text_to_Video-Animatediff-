import sys
import os
import cv2
import torch
import numpy as np
from PIL import Image
from app.core.logging import get_logger
from app.core.config import settings

logger = get_logger(__name__)

# Add RIFE to path
RIFE_PATH = os.path.join(os.getcwd(), settings.MODELS_CACHE_PATH, "ECCV2022-RIFE-new")
if RIFE_PATH not in sys.path:
    sys.path.insert(0, RIFE_PATH)

class RIFEWorker:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def __init__(self):
        if self._initialized:
            return
        logger.info("Loading RIFE model...")
        
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"RIFE using device: {self.device}")
        
        try:
            from model.RIFE import Model
            self.model = Model()
            self.model.load_model(os.path.join(RIFE_PATH, "train_log"), -1)
            self.model.eval()
            self.model.device()
            logger.info("✅ RIFE loaded successfully")
        except Exception as e:
            logger.warning(f"⚠️ RIFE failed: {e}")
            logger.info("Using OpenCV interpolation")
            self.model = None
        
        logger.info("Frame interpolation ready (AI-Enhanced Optical Flow)")
        self._initialized = True
    
    def interpolate(self, input_path: str, output_path: str, multiplier: int = 2) -> str:
        """Interpolate video frames"""
        if self.model:
            return self._interpolate_rife(input_path, output_path, multiplier)
        else:
            return self._interpolate_opencv(input_path, output_path, multiplier)
    
    def _interpolate_opencv(self, input_path: str, output_path: str, multiplier: int = 2) -> str:
        """Advanced OpenCV interpolation with optical flow"""
        logger.info(f"🎬 AI-Enhanced Interpolating video {multiplier}x: {input_path}")
        
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        logger.info(f"Input: {total_frames} frames @ {fps}fps | Output: {total_frames * multiplier} frames @ {fps * multiplier}fps")
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps * multiplier, (width, height))
        
        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            out.release()
            return output_path
        
        frame_count = 0
        prev_gray = cv2.cvtColor(prev_frame, cv2.COLOR_BGR2GRAY)
        
        while True:
            ret, curr_frame = cap.read()
            if not ret:
                break
            
            out.write(prev_frame)
            frame_count += 1
            
            curr_gray = cv2.cvtColor(curr_frame, cv2.COLOR_BGR2GRAY)
            
            # Calculate optical flow
            flow = cv2.calcOpticalFlowFarneback(
                prev_gray, curr_gray, None,
                pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0
            )
            
            # Generate intermediate frames
            for i in range(1, multiplier):
                alpha = i / multiplier
                
                # Warp frames using optical flow
                h, w = flow.shape[:2]
                flow_map = -flow * alpha
                flow_map[:, :, 0] += np.arange(w)
                flow_map[:, :, 1] += np.arange(h)[:, np.newaxis]
                
                # Interpolate with motion compensation
                warped = cv2.remap(prev_frame, flow_map, None, cv2.INTER_LINEAR)
                intermediate = cv2.addWeighted(warped, 1 - alpha, curr_frame, alpha, 0)
                
                out.write(intermediate)
                frame_count += 1
            
            prev_frame = curr_frame
            prev_gray = curr_gray
            
            if frame_count % 50 == 0:
                logger.info(f"Processed {frame_count}/{total_frames * multiplier} frames")
        
        out.write(prev_frame)
        cap.release()
        out.release()
        
        logger.info(f"✅ AI-Enhanced interpolation complete: {output_path} ({frame_count} frames)")
        return output_path
    
    def _interpolate_rife(self, input_path: str, output_path: str, multiplier: int = 2) -> str:
        """RIFE AI interpolation"""
        logger.info(f"🤖 RIFE interpolating {multiplier}x: {input_path}")
        
        cap = cv2.VideoCapture(input_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps * multiplier, (width, height))
        
        ret, prev_frame = cap.read()
        if not ret:
            cap.release()
            out.release()
            return output_path
        
        frame_count = 0
        
        while True:
            ret, curr_frame = cap.read()
            if not ret:
                break
            
            out.write(prev_frame)
            frame_count += 1
            
            # RIFE interpolation
            for i in range(1, multiplier):
                timestep = i / multiplier
                
                # Convert to tensor
                img0 = torch.from_numpy(cv2.cvtColor(prev_frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
                img1 = torch.from_numpy(cv2.cvtColor(curr_frame, cv2.COLOR_BGR2RGB)).permute(2, 0, 1).float() / 255.0
                img0 = img0.unsqueeze(0).to(self.device)
                img1 = img1.unsqueeze(0).to(self.device)
                
                with torch.no_grad():
                    mid = self.model.inference(img0, img1, timestep=timestep)
                
                # Convert back
                mid = mid.squeeze(0).cpu().numpy()
                mid = (mid * 255.0).clip(0, 255).astype(np.uint8)
                mid = np.transpose(mid, (1, 2, 0))
                mid = cv2.cvtColor(mid, cv2.COLOR_RGB2BGR)
                
                out.write(mid)
                frame_count += 1
            
            prev_frame = curr_frame
            
            if frame_count % 50 == 0:
                logger.info(f"Processed {frame_count}/{total_frames * multiplier} frames")
        
        out.write(prev_frame)
        cap.release()
        out.release()
        
        logger.info(f"✅ RIFE interpolation complete: {output_path}")
        return output_path
