"""Fixtures partagées : images synthétiques, faux encodeurs et index de test."""

from __future__ import annotations

import json
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from clipsearch.dataset import Manifest
from clipsearch.index import ImageIndex


def make_image(color: tuple[int, int, int], size: tuple[int, int] = (32, 24)) -> Image.Image:
    """Crée une image RGB uniforme."""
    return Image.new("RGB", size, color)


def image_bytes(color: tuple[int, int, int], fmt: str = "PNG") -> bytes:
    """Sérialise une image uniforme dans un format donné."""
    buffer = BytesIO()
    make_image(color).save(buffer, format=fmt)
    return buffer.getvalue()


def mean_rgb(image: Image.Image) -> tuple[float, float, float]:
    array = np.asarray(image.convert("RGB"), dtype=np.float32).reshape(-1, 3).mean(axis=0)
    return float(array[0]), float(array[1]), float(array[2])


class FakeEncoder:
    """Encodeur déterministe en 4 dimensions : la couleur moyenne donne le vecteur.

    Les textes contenant « red », « green » ou « blue » pointent vers la couleur
    correspondante ; tout autre texte pointe vers une direction neutre.
    """

    embedding_dim = 4

    def __init__(self, model_id: str = "fake/clip-test", batch_size: int = 2) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.image_calls = 0
        self.text_calls = 0
        self.seen_texts: list[str] = []

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        self.image_calls += 1
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        rows = []
        for image in images:
            red, green, blue = mean_rgb(image)
            rows.append([red / 255.0 + 0.05, green / 255.0 + 0.05, blue / 255.0 + 0.05, 0.05])
        return np.asarray(rows, dtype=np.float32)

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        self.text_calls += 1
        self.seen_texts.extend(texts)
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        rows = []
        for text in texts:
            lowered = text.lower()
            if "red" in lowered:
                rows.append([1.0, 0.05, 0.05, 0.05])
            elif "green" in lowered:
                rows.append([0.05, 1.0, 0.05, 0.05])
            elif "blue" in lowered:
                rows.append([0.05, 0.05, 1.0, 0.05])
            else:
                rows.append([0.25, 0.25, 0.25, 1.0])
        return np.asarray(rows, dtype=np.float32)


class FakeCaptioner:
    """Générateur de légendes déterministe d'après la couleur dominante."""

    def __init__(self, model_id: str = "fake/blip-test", batch_size: int = 2) -> None:
        self.model_id = model_id
        self.batch_size = batch_size
        self.calls = 0

    def caption_batch(self, images: Sequence[Image.Image]) -> list[str]:
        self.calls += 1
        captions: list[str] = []
        for image in images:
            red, green, blue = mean_rgb(image)
            if red > 150 and green < 100 and blue < 100:
                captions.append("a red object on a white background")
            elif green > 150 and red < 100 and blue < 100:
                captions.append("a green object on a white background")
            elif blue > 150 and red < 100 and green < 100:
                captions.append("a blue object on a white background")
            else:
                captions.append("an object on a white background")
        return captions


@pytest.fixture
def colors_dir(tmp_path: Path) -> Path:
    """Trois images unies (rouge, vert, bleu) dans un sous-dossier."""
    folder = tmp_path / "photos"
    folder.mkdir()
    make_image((230, 20, 20)).save(folder / "red.png")
    make_image((20, 220, 20)).save(folder / "green.png")
    make_image((20, 20, 230)).save(folder / "blue.png")
    return folder


@pytest.fixture
def index(tmp_path: Path) -> ImageIndex:
    """Index vide isolé dans un dossier temporaire."""
    return ImageIndex(tmp_path / "artifacts" / "index", tmp_path / "artifacts" / "library")


@pytest.fixture
def populated_index(index: ImageIndex, colors_dir: Path) -> ImageIndex:
    """Index contenant les trois images encodées et décrites avec les faux modèles."""
    encoder = FakeEncoder()
    captioner = FakeCaptioner()
    report = index.add_paths(
        [colors_dir / "red.png", colors_dir / "green.png", colors_dir / "blue.png"]
    )
    assert report.added_count == 3
    index.embed_pending(encoder)
    index.caption_missing(captioner)
    index.ensure_caption_embeddings(encoder)
    index.save()
    return index


@pytest.fixture
def manifest(tmp_path: Path, colors_dir: Path) -> Manifest:
    """Manifeste de test cohérent avec ``colors_dir`` et les faux modèles."""
    payload = {
        "name": "Jeu de test",
        "description": "Trois images unies",
        "images": [
            {
                "id": "red",
                "file": "photos/red.png",
                "title": "Rouge",
                "reference_captions": ["a red object", "a red shape"],
            },
            {
                "id": "green",
                "file": "photos/green.png",
                "title": "Vert",
                "reference_captions": ["a green object", "a green shape"],
            },
            {
                "id": "blue",
                "file": "photos/blue.png",
                "title": "Bleu",
                "reference_captions": ["a blue object", "a blue shape"],
            },
        ],
        "queries": [
            {"query": "a red object", "relevant": ["red"], "category": "couleur"},
            {"query": "a green object", "relevant": ["green"], "category": "couleur"},
            {"query": "a blue object", "relevant": ["blue"], "category": "couleur"},
        ],
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return Manifest.load(path)
