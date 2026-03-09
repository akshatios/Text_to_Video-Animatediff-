"""
Video generation workers.

- AnimateDiffWorker (animatediff_worker.py) - AnimateDiff + LoRA
- RIFEWorker        (rife_worker.py)        - Frame interpolation
- ESRGANWorker      (esrgan_worker.py)      - Video upscaling
"""
from .animatediff_worker import AnimateDiffWorker
