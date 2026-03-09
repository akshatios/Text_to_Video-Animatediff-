import os
from app.core.config import settings

class TempStorage:
    def __init__(self):
        self.base_path = settings.TEMP_STORAGE_PATH
        os.makedirs(self.base_path, exist_ok=True)
    
    def get_temp_path(self, job_id: str) -> str:
        return os.path.join(self.base_path, f"{job_id}.mp4")