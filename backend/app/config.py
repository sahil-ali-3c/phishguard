from pydantic import Field
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    # JWT configuration
    JWT_SECRET_KEY: str = Field('change-me-in-production', env='JWT_SECRET_KEY')
    JWT_ALGORITHM: str = Field('HS256', env='JWT_ALGORITHM')
    ACCESS_TOKEN_EXPIRE_MINUTES: int = Field(60, env='ACCESS_TOKEN_EXPIRE_MINUTES')

    # Storage & ML models
    DATABASE_URL: str = Field('', env='DATABASE_URL')
    IMAGE_CLASSIFIER_MODEL: str = Field(
        'backend/models/screenshot_classifier.keras',
        env='IMAGE_CLASSIFIER_MODEL',
    )
    URL_CLASSIFIER_MODEL: str = Field(
        'backend/models/url_classifier.joblib',
        env='URL_CLASSIFIER_MODEL',
    )
    MAX_IMAGE_UPLOAD_BYTES: int = Field(25 * 1024 * 1024, env='MAX_IMAGE_UPLOAD_BYTES')

    class Config:
        env_file = '.env'
        env_file_encoding = 'utf-8'
        extra = 'ignore'

# Instantiate settings for import elsewhere
settings = Settings()
