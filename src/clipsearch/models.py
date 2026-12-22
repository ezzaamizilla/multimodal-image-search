"""Encapsulation des modèles CLIP (encodeur) et BLIP (génération de légendes).

Les imports de PyTorch et Transformers sont volontairement paresseux : les tests
unitaires et l'interface peuvent démarrer sans charger les poids des modèles.
"""

from __future__ import annotations

import gc
import sys
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
from PIL import Image

from clipsearch.config import DEFAULT_BLIP_MODEL, DEFAULT_CLIP_MODEL


class ImageEncoder(Protocol):
    """Interface minimale attendue par l'index pour encoder textes et images."""

    model_id: str
    batch_size: int

    @property
    def embedding_dim(self) -> int: ...

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class Captioner(Protocol):
    """Interface minimale attendue par l'index pour générer des légendes."""

    model_id: str
    batch_size: int

    def caption_batch(self, images: Sequence[Image.Image]) -> list[str]: ...


def resolve_device(requested: str = "auto") -> str:
    """Choisit le périphérique d'exécution (CUDA, MPS ou CPU)."""
    import torch

    if requested != "auto":
        if requested.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA demandé (CLIPSEARCH_DEVICE) mais aucun GPU CUDA n'est disponible."
            )
        return requested
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps"
    return "cpu"


def normalize_rows(vectors: np.ndarray) -> np.ndarray:
    """Normalise des lignes en norme L2 (similarité cosinus = produit scalaire)."""
    array = np.asarray(vectors, dtype=np.float32)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    norms = np.linalg.norm(array, axis=1, keepdims=True)
    return (array / np.clip(norms, 1e-12, None)).astype(np.float32)


def release_models(*models: object) -> None:
    """Décharge des modèles et libère la mémoire (utile sur machine sans GPU)."""
    for model in models:
        unload = getattr(model, "unload", None)
        if callable(unload):
            unload()
    gc.collect()
    torch = sys.modules.get("torch")
    if torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()


class ClipEncoder:
    """Encodeur CLIP : images et textes dans un même espace normalisé."""

    def __init__(
        self,
        model_id: str = DEFAULT_CLIP_MODEL,
        *,
        device: str = "auto",
        batch_size: int = 8,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = max(1, batch_size)
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._device: str | None = None
        self._embedding_dim: int | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def resolved_device(self) -> str:
        return self._device or self.device

    @property
    def embedding_dim(self) -> int:
        if self._embedding_dim is None:
            raise RuntimeError("Le modèle CLIP n'est pas encore chargé.")
        return self._embedding_dim

    def load(self) -> ClipEncoder:
        """Charge le processeur et le modèle (téléchargement au premier appel)."""
        if self._model is not None:
            return self
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._device = resolve_device(self.device)
        self._processor = CLIPProcessor.from_pretrained(self.model_id)
        model = CLIPModel.from_pretrained(self.model_id)
        self._model = model.to(self._device).eval()
        self._embedding_dim = int(self._model.config.projection_dim)
        return self

    def unload(self) -> None:
        """Libère le modèle et le processeur de la mémoire."""
        self._model = None
        self._processor = None
        self._torch = None
        self._device = None
        self._embedding_dim = None

    def _ensure_loaded(self) -> None:
        if self._model is None:
            self.load()

    def _feature_tensor(self, output: Any) -> Any:
        torch = self._torch
        if torch.is_tensor(output):
            return output
        for attribute in ("image_embeds", "text_embeds", "pooler_output"):
            value = getattr(output, attribute, None)
            if value is not None and torch.is_tensor(value):
                return value
        if isinstance(output, (tuple, list)) and output and torch.is_tensor(output[0]):
            return output[0]
        raise TypeError(f"Sortie CLIP inattendue : {type(output)!r}")

    def encode_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Retourne des embeddings d'images L2-normalisés, shape (n, dim)."""
        self._ensure_loaded()
        if not images:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        torch = self._torch
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = [image.convert("RGB") for image in images[start : start + self.batch_size]]
                inputs = self._processor(images=batch, return_tensors="pt")
                inputs = {key: value.to(self._device) for key, value in inputs.items()}
                output = self._model.get_image_features(**inputs)
                features = self._feature_tensor(output)
                chunks.append(features.detach().cpu().float().numpy())
        return normalize_rows(np.concatenate(chunks, axis=0))

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Retourne des embeddings de textes L2-normalisés, shape (n, dim)."""
        self._ensure_loaded()
        if not texts:
            return np.zeros((0, self.embedding_dim), dtype=np.float32)
        torch = self._torch
        cleaned = [str(text) for text in texts]
        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(cleaned), self.batch_size):
                batch = cleaned[start : start + self.batch_size]
                inputs = self._processor(
                    text=batch, return_tensors="pt", padding=True, truncation=True
                )
                inputs = {key: value.to(self._device) for key, value in inputs.items()}
                output = self._model.get_text_features(**inputs)
                features = self._feature_tensor(output)
                chunks.append(features.detach().cpu().float().numpy())
        return normalize_rows(np.concatenate(chunks, axis=0))


class BlipCaptioner:
    """Générateur de légendes BLIP (légendes en anglais, CPU compatible)."""

    def __init__(
        self,
        model_id: str = DEFAULT_BLIP_MODEL,
        *,
        device: str = "auto",
        batch_size: int = 4,
        max_new_tokens: int = 30,
        num_beams: int = 3,
        no_repeat_ngram_size: int = 3,
    ) -> None:
        self.model_id = model_id
        self.device = device
        self.batch_size = max(1, batch_size)
        self.max_new_tokens = max_new_tokens
        self.num_beams = num_beams
        # Interdit la répétition d'un même n-gramme (0 = désactivé). Sans ce
        # garde-fou, BLIP part parfois en boucle sur les images difficiles.
        self.no_repeat_ngram_size = max(0, int(no_repeat_ngram_size))
        self._model: Any = None
        self._processor: Any = None
        self._torch: Any = None
        self._device: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def resolved_device(self) -> str:
        return self._device or self.device

    def load(self) -> BlipCaptioner:
        """Charge le processeur et le modèle BLIP."""
        if self._model is not None:
            return self
        import torch
        from transformers import BlipForConditionalGeneration, BlipProcessor

        self._torch = torch
        self._device = resolve_device(self.device)
        self._processor = BlipProcessor.from_pretrained(self.model_id)
        model = BlipForConditionalGeneration.from_pretrained(self.model_id)
        self._model = model.to(self._device).eval()
        return self

    def unload(self) -> None:
        """Libère le modèle et le processeur de la mémoire."""
        self._model = None
        self._processor = None
        self._torch = None
        self._device = None

    def caption_batch(self, images: Sequence[Image.Image]) -> list[str]:
        """Génère une légende par image, par lots de ``batch_size``."""
        if not images:
            return []
        if self._model is None:
            self.load()
        torch = self._torch
        captions: list[str] = []
        with torch.inference_mode():
            for start in range(0, len(images), self.batch_size):
                batch = [image.convert("RGB") for image in images[start : start + self.batch_size]]
                inputs = self._processor(images=batch, return_tensors="pt")
                inputs = {key: value.to(self._device) for key, value in inputs.items()}
                generation_options: dict[str, Any] = {
                    "max_new_tokens": self.max_new_tokens,
                    "num_beams": self.num_beams,
                }
                if self.no_repeat_ngram_size > 0:
                    generation_options["no_repeat_ngram_size"] = self.no_repeat_ngram_size
                generated = self._model.generate(**inputs, **generation_options)
                decoded = self._processor.batch_decode(generated, skip_special_tokens=True)
                captions.extend(" ".join(text.split()) for text in decoded)
        return captions

    def caption(self, image: Image.Image) -> str:
        """Génère la légende d'une seule image."""
        return self.caption_batch([image])[0]
