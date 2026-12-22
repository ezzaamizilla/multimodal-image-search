"""Configuration du projet, surchargeable par variables d'environnement."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"
DEFAULT_BLIP_MODEL = "Salesforce/blip-image-captioning-base"


def _resolve(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        return (PROJECT_ROOT / path).resolve()
    return path.resolve()


def _int_env(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    """Paramètres immuables de l'application."""

    project_root: Path
    data_dir: Path
    artifacts_dir: Path
    library_dir: Path
    index_dir: Path
    samples_dir: Path
    clip_model: str
    blip_model: str
    device: str
    batch_size: int
    blip_max_new_tokens: int
    blip_num_beams: int
    blip_no_repeat_ngram: int

    @property
    def metadata_path(self) -> Path:
        return self.index_dir / "metadata.json"

    @property
    def embeddings_path(self) -> Path:
        return self.index_dir / "embeddings.npz"

    @property
    def caption_embeddings_path(self) -> Path:
        return self.index_dir / "caption_embeddings.npz"

    @property
    def benchmark_path(self) -> Path:
        return self.artifacts_dir / "benchmark.json"

    @property
    def sample_manifest_path(self) -> Path:
        return self.samples_dir / "manifest.json"

    def ensure_dirs(self) -> None:
        for directory in (self.data_dir, self.artifacts_dir, self.library_dir, self.index_dir):
            directory.mkdir(parents=True, exist_ok=True)

    @classmethod
    def from_env(cls) -> Settings:
        data_dir = _resolve(os.getenv("CLIPSEARCH_DATA_DIR", "data"))
        artifacts_dir = _resolve(os.getenv("CLIPSEARCH_ARTIFACTS_DIR", "artifacts"))
        return cls(
            project_root=PROJECT_ROOT,
            data_dir=data_dir,
            artifacts_dir=artifacts_dir,
            library_dir=artifacts_dir / "library",
            index_dir=artifacts_dir / "index",
            samples_dir=data_dir / "samples",
            clip_model=os.getenv("CLIPSEARCH_CLIP_MODEL", DEFAULT_CLIP_MODEL).strip()
            or DEFAULT_CLIP_MODEL,
            blip_model=os.getenv("CLIPSEARCH_BLIP_MODEL", DEFAULT_BLIP_MODEL).strip()
            or DEFAULT_BLIP_MODEL,
            device=os.getenv("CLIPSEARCH_DEVICE", "auto").strip() or "auto",
            batch_size=_int_env("CLIPSEARCH_BATCH_SIZE", 8),
            blip_max_new_tokens=_int_env("CLIPSEARCH_BLIP_MAX_TOKENS", 30, minimum=8),
            blip_num_beams=_int_env("CLIPSEARCH_BLIP_BEAMS", 3),
            # 0 désactive le garde-fou anti-répétition de la génération BLIP.
            blip_no_repeat_ngram=_int_env("CLIPSEARCH_BLIP_NO_REPEAT_NGRAM", 3, minimum=0),
        )


settings = Settings.from_env()
