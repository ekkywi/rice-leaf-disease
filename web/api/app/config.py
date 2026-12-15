from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

CLASS_NAMES = [
    "bacterial_leaf_blight",
    "brown_spot",
    "healthy",
    "leaf_blast",
    "leaf_scald",
    "narrow_brown_spot",
    "neck_blast",
    "rice_hispa",
    "sheath_blight",
    "tungro",
]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    model_path: str = ""
    cors_origins: str = "http://localhost:3000"
    image_size: int = 224

    @property
    def cors_origins_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def class_names(self) -> list[str]:
        return list(CLASS_NAMES)


@lru_cache
def get_settings() -> Settings:
    return Settings()