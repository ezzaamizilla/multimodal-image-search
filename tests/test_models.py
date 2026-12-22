"""Tests des utilitaires de modèles (sans téléchargement de poids)."""

from __future__ import annotations

import os

import numpy as np
import pytest
from PIL import Image

from clipsearch.models import (
    BlipCaptioner,
    ClipEncoder,
    normalize_rows,
    release_models,
    resolve_device,
)

RUN_SLOW = os.getenv("CLIPSEARCH_RUN_SLOW") == "1"


def test_normalize_rows_unit_norm() -> None:
    vectors = np.array([[3.0, 4.0], [0.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
    normalized = normalize_rows(vectors)
    assert normalized.shape == (3, 2)
    assert normalized.dtype == np.float32
    norms = np.linalg.norm(normalized, axis=1)
    assert norms[0] == pytest.approx(1.0, abs=1e-6)
    assert norms[1] == pytest.approx(0.0, abs=1e-6)
    assert normalized[2].tolist() == pytest.approx([-1.0, 0.0])


def test_normalize_rows_accepts_1d() -> None:
    normalized = normalize_rows(np.array([1.0, 1.0], dtype=np.float32))
    assert normalized.shape == (1, 2)
    assert np.linalg.norm(normalized[0]) == pytest.approx(1.0, abs=1e-6)


def test_resolve_device_explicit_cpu() -> None:
    assert resolve_device("cpu") == "cpu"


def test_resolve_device_rejects_cuda_without_gpu() -> None:
    torch = pytest.importorskip("torch")
    if torch.cuda.is_available():
        pytest.skip("GPU CUDA présente : le cas d'erreur ne s'applique pas.")
    with pytest.raises(RuntimeError, match="CUDA"):
        resolve_device("cuda")


def test_resolve_device_auto_returns_known_device() -> None:
    assert resolve_device("auto") in {"cpu", "cuda", "mps"}


def test_encoder_and_captioner_start_unloaded() -> None:
    encoder = ClipEncoder("fake/clip", device="cpu", batch_size=0)
    captioner = BlipCaptioner("fake/blip", device="cpu", batch_size=0)
    assert not encoder.is_loaded
    assert not captioner.is_loaded
    assert encoder.batch_size == 1
    assert captioner.batch_size == 1
    assert captioner.no_repeat_ngram_size == 3
    with pytest.raises(RuntimeError, match="pas encore chargé"):
        _ = encoder.embedding_dim
    assert encoder.resolved_device == "cpu"


def test_unload_resets_state() -> None:
    encoder = ClipEncoder("fake/clip", device="cpu")
    encoder._model = object()  # simule un modèle chargé
    encoder._embedding_dim = 512
    assert encoder.is_loaded
    assert encoder.embedding_dim == 512
    release_models(encoder)
    assert not encoder.is_loaded
    with pytest.raises(RuntimeError):
        _ = encoder.embedding_dim

    captioner = BlipCaptioner("fake/blip", device="cpu")
    captioner._model = object()
    assert captioner.is_loaded
    captioner.unload()
    assert not captioner.is_loaded


class _FakeTensor:
    def to(self, device: str) -> _FakeTensor:
        return self


class _FakeInferenceMode:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: object) -> bool:
        return False


class _FakeTorch:
    inference_mode = _FakeInferenceMode


@pytest.mark.parametrize(("ngram", "expected"), [(3, 3), (0, None)])
def test_blip_caption_batch_forwards_generation_options(ngram: int, expected: int | None) -> None:
    seen: dict[str, object] = {}

    class FakeProcessor:
        def __call__(self, images, return_tensors: str = "pt"):
            assert len(images) == 1
            return {"pixel_values": _FakeTensor()}

        def batch_decode(self, generated, skip_special_tokens: bool = True):
            return [" a fake   caption "]

    class FakeModel:
        def generate(self, **kwargs):
            seen.update(kwargs)
            return ["tokens"]

    captioner = BlipCaptioner(
        "fake/blip",
        device="cpu",
        batch_size=1,
        max_new_tokens=20,
        num_beams=2,
        no_repeat_ngram_size=ngram,
    )
    captioner._model = FakeModel()
    captioner._processor = FakeProcessor()
    captioner._torch = _FakeTorch
    captioner._device = "cpu"
    captions = captioner.caption_batch([Image.new("RGB", (8, 8), (1, 2, 3))])
    assert captions == ["a fake caption"]
    assert seen["max_new_tokens"] == 20
    assert seen["num_beams"] == 2
    assert seen.get("no_repeat_ngram_size") == expected


@pytest.mark.slow
@pytest.mark.skipif(not RUN_SLOW, reason="Définir CLIPSEARCH_RUN_SLOW=1 pour les vrais modèles.")
def test_real_clip_embeddings_are_relevant() -> None:
    from clipsearch.config import DEFAULT_CLIP_MODEL

    encoder = ClipEncoder(DEFAULT_CLIP_MODEL, device="cpu", batch_size=2)
    try:
        images = [
            Image.new("RGB", (64, 64), (220, 30, 30)),
            Image.new("RGB", (64, 64), (20, 60, 220)),
        ]
        image_vectors = encoder.encode_images(images)
        text_vectors = encoder.encode_texts(["a red square", "a blue square"])
    finally:
        release_models(encoder)
    assert image_vectors.shape == (2, encoder.embedding_dim if encoder.is_loaded else 512)
    similarity = image_vectors @ text_vectors.T
    assert similarity[0, 0] > similarity[0, 1]
    assert similarity[1, 1] > similarity[1, 0]


@pytest.mark.slow
@pytest.mark.skipif(not RUN_SLOW, reason="Définir CLIPSEARCH_RUN_SLOW=1 pour les vrais modèles.")
def test_real_blip_caption() -> None:
    from clipsearch.config import DEFAULT_BLIP_MODEL

    captioner = BlipCaptioner(DEFAULT_BLIP_MODEL, device="cpu", batch_size=1, num_beams=1)
    try:
        caption = captioner.caption(Image.new("RGB", (224, 224), (20, 20, 230)))
    finally:
        release_models(captioner)
    assert isinstance(caption, str)
    assert len(caption.split()) >= 2
