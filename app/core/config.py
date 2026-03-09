from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    APP_NAME: str = "AI Video Generator API"
    TEMP_STORAGE_PATH: str = "video_generate"
    MODELS_CACHE_PATH: str = "models_cache"
    MAX_VIDEO_DURATION: int = 60
    
    class Config:
        env_file = ".env"

settings = Settings()
