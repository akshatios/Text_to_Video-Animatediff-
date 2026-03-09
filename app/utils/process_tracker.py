import os
from datetime import datetime
from pathlib import Path
from app.core.config import settings

class ProcessTracker:
    _instance = None
 
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.temp_dir = Path(settings.TEMP_STORAGE_PATH).parent / "outputs" / "process_logs"
        self.temp_dir.mkdir(parents=True, exist_ok=True)
    
    def log_step(self, job_id: str, step: str, file_path: str = None, status: str = "started", error: str = None):
        log_file = self.temp_dir / f"{job_id}_process.log"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(f"\n{'='*60}\n")
            f.write(f"⏰ Time: {timestamp}\n")
            f.write(f"📍 Step: {step}\n")
            f.write(f"🔄 Status: {status}\n")
            if file_path:
                f.write(f"📁 File: {file_path}\n")
            if error:
                f.write(f"❌ Error: {error}\n")
            f.write(f"{'='*60}\n")
    
    def log_error(self, job_id: str, step: str, error: str, file_path: str = None):
        self.log_step(job_id, step, file_path, "failed", error)
    
    def get_log_path(self, job_id: str) -> str:
        return str(self.temp_dir / f"{job_id}_process.log")

tracker = ProcessTracker()
