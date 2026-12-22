"""Bibliothèque d'images persistante : métadonnées, embeddings CLIP et légendes BLIP."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from clipsearch.models import Captioner, ImageEncoder, normalize_rows

MODES = ("clip", "blip", "hybrid")
SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif"}
FORMAT_EXTENSIONS = {
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
    "BMP": ".bmp",
    "GIF": ".gif",
}
ProgressCallback = Callable[[int, int], None]


class SearchError(ValueError):
    """Erreur fonctionnelle de recherche (index vide, descriptions absentes...)."""


class ModelMismatchError(SearchError):
    """Les embeddings de l'index proviennent d'un autre modèle CLIP."""


@dataclass
class ImageRecord:
    """Une image importée dans la bibliothèque."""

    id: str
    filename: str
    stored_name: str
    sha256: str
    size_bytes: int
    width: int
    height: int
    added_at: str
    embedding_dim: int | None = None
    caption: str | None = None
    caption_model: str | None = None
    caption_generated_at: str | None = None
    source_id: str | None = None
    title: str | None = None

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ImageRecord:
        allowed = {name for name in cls.__dataclass_fields__}
        filtered = {key: value for key, value in payload.items() if key in allowed}
        return cls(**filtered)  # type: ignore[arg-type]


@dataclass
class AddReport:
    """Résumé d'un import (ajouts, doublons, erreurs)."""

    added: list[str] = field(default_factory=list)
    duplicates: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    @property
    def added_count(self) -> int:
        return len(self.added)

    @property
    def duplicate_count(self) -> int:
        return len(self.duplicates)

    def merge(self, other: AddReport) -> None:
        self.added.extend(other.added)
        self.duplicates.extend(other.duplicates)
        self.errors.extend(other.errors)


@dataclass(frozen=True)
class IndexStats:
    """Indicateurs de l'index pour l'affichage."""

    total: int
    embedded: int
    captioned: int
    caption_embedded: int
    embedding_dim: int | None

    @property
    def pending_embeddings(self) -> int:
        return self.total - self.embedded

    @property
    def pending_captions(self) -> int:
        return self.total - self.captioned


@dataclass(frozen=True)
class SearchResult:
    """Un résultat de recherche classé."""

    rank: int
    record: ImageRecord
    score: float
    clip_score: float | None
    caption_score: float | None


def _now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _inspect_image(data: bytes) -> tuple[str, int, int]:
    """Valide les octets d'une image et retourne (extension, largeur, hauteur)."""
    try:
        with Image.open(BytesIO(data)) as image:
            image_format = (image.format or "").upper()
            width, height = image.size
            image.verify()
    except Exception as exc:  # Pillow lève plusieurs types d'exceptions
        raise ValueError(f"image illisible ({exc})") from exc
    extension = FORMAT_EXTENSIONS.get(image_format)
    if extension is None:
        raise ValueError(f"format d'image non pris en charge : {image_format or 'inconnu'}")
    if width <= 0 or height <= 0:
        raise ValueError("dimensions d'image invalides")
    return extension, int(width), int(height)


def _save_npz(path: Path, arrays: dict[str, np.ndarray]) -> None:
    if not arrays:
        if path.exists():
            path.unlink()
        return
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def _load_npz(path: Path) -> dict[str, np.ndarray]:
    if not path.exists():
        return {}
    loaded: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as data:
        for key in data.files:
            array = np.asarray(data[key], dtype=np.float32)
            if array.ndim == 1 and array.size > 0:
                loaded[key] = array
    return loaded


def iter_image_files(folder: Path, *, recursive: bool = True) -> list[Path]:
    """Liste les fichiers image pris en charge d'un dossier, triés par nom."""
    if not folder.exists():
        raise FileNotFoundError(f"Dossier introuvable : {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Ce chemin n'est pas un dossier : {folder}")
    iterator = folder.rglob("*") if recursive else folder.glob("*")
    files = [
        path for path in iterator if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return sorted(files, key=lambda item: str(item).lower())


class ImageIndex:
    """Index local : ``metadata.json`` + ``embeddings.npz`` + images copiées."""

    def __init__(self, index_dir: Path, library_dir: Path | None = None) -> None:
        self.index_dir = Path(index_dir)
        self.library_dir = Path(library_dir) if library_dir else self.index_dir.parent / "library"
        self.metadata_path = self.index_dir / "metadata.json"
        self.embeddings_path = self.index_dir / "embeddings.npz"
        self.caption_embeddings_path = self.index_dir / "caption_embeddings.npz"
        self.records: dict[str, ImageRecord] = {}
        self.embeddings: dict[str, np.ndarray] = {}
        self.caption_embeddings: dict[str, np.ndarray] = {}
        self.embedding_model_id: str | None = None

    # ------------------------------------------------------------------ lecture / écriture
    def load(self) -> ImageIndex:
        """Recharge l'index depuis le disque (tolérant aux fichiers absents)."""
        self.records = {}
        self.embeddings = {}
        self.caption_embeddings = {}
        self.embedding_model_id = None
        if self.metadata_path.exists():
            payload = json.loads(self.metadata_path.read_text(encoding="utf-8"))
            self.embedding_model_id = payload.get("embedding_model")
            for item in payload.get("records", []):
                record = ImageRecord.from_dict(item)
                self.records[record.id] = record
        self.embeddings = {
            key: value
            for key, value in _load_npz(self.embeddings_path).items()
            if key in self.records
        }
        self.caption_embeddings = {
            key: value
            for key, value in _load_npz(self.caption_embeddings_path).items()
            if key in self.records
        }
        return self

    def save(self) -> None:
        """Écrit les métadonnées et les embeddings de façon atomique."""
        self.index_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "saved_at": _now_iso(),
            "embedding_model": self.embedding_model_id,
            "records": [record.to_dict() for record in self.records.values()],
        }
        temporary = self.metadata_path.with_name(self.metadata_path.name + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(self.metadata_path)
        _save_npz(self.embeddings_path, self.embeddings)
        _save_npz(self.caption_embeddings_path, self.caption_embeddings)

    # ------------------------------------------------------------------ consultation
    def records_sorted(self) -> list[ImageRecord]:
        return sorted(
            self.records.values(), key=lambda record: (record.filename.lower(), record.id)
        )

    def record_path(self, record: ImageRecord) -> Path:
        return self.library_dir / record.stored_name

    def stats(self) -> IndexStats:
        dims = {int(vector.shape[0]) for vector in self.embeddings.values()}
        return IndexStats(
            total=len(self.records),
            embedded=sum(1 for record_id in self.records if record_id in self.embeddings),
            captioned=sum(1 for record in self.records.values() if record.caption),
            caption_embedded=sum(
                1 for record_id in self.records if record_id in self.caption_embeddings
            ),
            embedding_dim=next(iter(dims)) if len(dims) == 1 else None,
        )

    def missing_embedding_ids(self) -> list[str]:
        return [record.id for record in self.records_sorted() if record.id not in self.embeddings]

    def missing_caption_ids(self) -> list[str]:
        return [record.id for record in self.records_sorted() if not record.caption]

    # ------------------------------------------------------------------ import
    def _ingest(
        self,
        filename: str,
        data: bytes,
        *,
        source_id: str | None = None,
        title: str | None = None,
    ) -> tuple[ImageRecord, bool]:
        if not data:
            raise ValueError("fichier vide")
        sha256 = hashlib.sha256(data).hexdigest()
        image_id = sha256[:16]
        existing = self.records.get(image_id)
        if existing is not None:
            updated = False
            if source_id and existing.source_id is None:
                existing.source_id = source_id
                updated = True
            if title and existing.title is None:
                existing.title = title
                updated = True
            if updated:
                self.save()
            return existing, False
        extension, width, height = _inspect_image(data)
        self.library_dir.mkdir(parents=True, exist_ok=True)
        stored_name = f"{image_id}{extension}"
        (self.library_dir / stored_name).write_bytes(data)
        record = ImageRecord(
            id=image_id,
            filename=Path(filename).name or stored_name,
            stored_name=stored_name,
            sha256=sha256,
            size_bytes=len(data),
            width=width,
            height=height,
            added_at=_now_iso(),
            source_id=source_id,
            title=title,
        )
        self.records[image_id] = record
        return record, True

    def add_paths(
        self,
        paths: Sequence[Path | str],
        *,
        source_id: str | None = None,
        title: str | None = None,
    ) -> AddReport:
        """Ajoute des fichiers images locaux (copiés dans la bibliothèque)."""
        report = AddReport()
        for raw_path in paths:
            path = Path(raw_path)
            try:
                record, created = self._ingest(
                    path.name, path.read_bytes(), source_id=source_id, title=title
                )
            except (OSError, ValueError) as exc:
                report.errors.append(f"{path.name} : {exc}")
                continue
            (report.added if created else report.duplicates).append(record.id)
        if report.added:
            self.save()
        return report

    def add_uploads(self, files: Sequence[tuple[str, bytes]]) -> AddReport:
        """Ajoute des images fournies en mémoire (upload Streamlit)."""
        report = AddReport()
        for filename, data in files:
            clean_name = Path(filename).name or "image"
            try:
                record, created = self._ingest(clean_name, data)
            except (OSError, ValueError) as exc:
                report.errors.append(f"{clean_name} : {exc}")
                continue
            (report.added if created else report.duplicates).append(record.id)
        if report.added:
            self.save()
        return report

    def remove(self, record_id: str) -> bool:
        record = self.records.pop(record_id, None)
        if record is None:
            return False
        self.embeddings.pop(record_id, None)
        self.caption_embeddings.pop(record_id, None)
        path = self.record_path(record)
        if path.exists():
            path.unlink()
        self.save()
        return True

    def clear(self) -> int:
        """Vide entièrement la bibliothèque et l'index."""
        count = len(self.records)
        for record in self.records.values():
            path = self.record_path(record)
            if path.exists():
                path.unlink()
        self.records = {}
        self.embeddings = {}
        self.caption_embeddings = {}
        self.embedding_model_id = None
        self.save()
        return count

    # ------------------------------------------------------------------ modèles
    def _check_encoder_model(self, encoder: ImageEncoder) -> None:
        if self.embedding_model_id and self.embedding_model_id != encoder.model_id:
            raise ModelMismatchError(
                "L'index a été encodé avec "
                f"{self.embedding_model_id}, pas {encoder.model_id}. "
                "Videz l'index ou relancez avec le même modèle CLIP."
            )

    def _load_rgb(self, record: ImageRecord) -> Image.Image:
        path = self.record_path(record)
        if not path.exists():
            raise FileNotFoundError(f"Image manquante dans la bibliothèque : {path}")
        with Image.open(path) as image:
            return image.convert("RGB").copy()

    def embed_pending(
        self,
        encoder: ImageEncoder,
        progress_callback: ProgressCallback | None = None,
        *,
        record_ids: Collection[str] | None = None,
    ) -> int:
        """Encode avec CLIP les images sans embedding (toutes, ou ``record_ids``)."""
        allowed = set(record_ids) if record_ids is not None else None
        pending = [
            self.records[record_id]
            for record_id in self.missing_embedding_ids()
            if allowed is None or record_id in allowed
        ]
        if not pending:
            return 0
        self._check_encoder_model(encoder)
        # La dimension est lue après le premier encodage : le modèle CLIP réel
        # n'est chargé qu'à ce moment-là (les faux encodeurs l'exposent d'emblée).
        dim: int | None = None
        batch_size = max(1, int(getattr(encoder, "batch_size", 8)))
        total = len(pending)
        done = 0
        for start in range(0, total, batch_size):
            chunk = pending[start : start + batch_size]
            images = [self._load_rgb(record) for record in chunk]
            vectors = normalize_rows(encoder.encode_images(images))
            if vectors.shape[0] != len(chunk):
                raise ModelMismatchError(
                    f"CLIP a renvoyé {vectors.shape[0]} vecteurs pour {len(chunk)} images."
                )
            if dim is None:
                dim = int(vectors.shape[1])
            elif vectors.shape[1] != dim:
                raise ModelMismatchError(
                    f"Embeddings CLIP de dimension {vectors.shape[1]} au lieu de {dim}."
                )
            for record, vector in zip(chunk, vectors, strict=True):
                self.embeddings[record.id] = vector.astype(np.float32)
                record.embedding_dim = int(vector.shape[0])
            self.embedding_model_id = encoder.model_id
            self.save()
            done += len(chunk)
            if progress_callback:
                progress_callback(done, total)
        return total

    def caption_missing(
        self,
        captioner: Captioner,
        progress_callback: ProgressCallback | None = None,
        *,
        record_ids: Collection[str] | None = None,
    ) -> int:
        """Génère avec BLIP les légendes manquantes (toutes, ou ``record_ids``)."""
        allowed = set(record_ids) if record_ids is not None else None
        pending = [
            self.records[record_id]
            for record_id in self.missing_caption_ids()
            if allowed is None or record_id in allowed
        ]
        if not pending:
            return 0
        batch_size = max(1, int(getattr(captioner, "batch_size", 4)))
        total = len(pending)
        done = 0
        for start in range(0, total, batch_size):
            chunk = pending[start : start + batch_size]
            images = [self._load_rgb(record) for record in chunk]
            captions = captioner.caption_batch(images)
            if len(captions) != len(chunk):
                raise RuntimeError(
                    f"BLIP a renvoyé {len(captions)} légendes pour {len(chunk)} images."
                )
            for record, caption in zip(chunk, captions, strict=True):
                cleaned = " ".join(str(caption).split())
                record.caption = cleaned or None
                record.caption_model = captioner.model_id
                record.caption_generated_at = _now_iso()
            self.save()
            done += len(chunk)
            if progress_callback:
                progress_callback(done, total)
        return total

    def ensure_caption_embeddings(
        self,
        encoder: ImageEncoder,
        progress_callback: ProgressCallback | None = None,
        *,
        record_ids: Collection[str] | None = None,
    ) -> int:
        """Encode les légendes BLIP dans l'espace texte CLIP (pour la recherche)."""
        allowed = set(record_ids) if record_ids is not None else None
        pending = [
            record
            for record in self.records_sorted()
            if record.caption
            and record.id not in self.caption_embeddings
            and (allowed is None or record.id in allowed)
        ]
        if not pending:
            return 0
        self._check_encoder_model(encoder)
        texts = [record.caption or "" for record in pending]
        vectors = normalize_rows(encoder.encode_texts(texts))
        dim = int(encoder.embedding_dim)
        if vectors.shape[1] != dim:
            raise ModelMismatchError(
                f"Embeddings de légendes de dimension {vectors.shape[1]} au lieu de {dim}."
            )
        for record, vector in zip(pending, vectors, strict=True):
            self.caption_embeddings[record.id] = vector.astype(np.float32)
        if self.embedding_model_id is None:
            self.embedding_model_id = encoder.model_id
        self.save()
        if progress_callback:
            progress_callback(len(pending), len(pending))
        return len(pending)

    # ------------------------------------------------------------------ recherche
    def _embedded_records(self) -> list[ImageRecord]:
        return [record for record in self.records_sorted() if record.id in self.embeddings]

    def ranked_scores(
        self,
        query_embeddings: np.ndarray,
        *,
        mode: str = "clip",
        alpha: float = 0.6,
    ) -> tuple[list[str], np.ndarray]:
        """Calcule les scores pour chaque requête (lignes) et chaque image (colonnes).

        Retourne ``(ids, scores)`` avec ``scores`` de forme ``(n_requêtes, n_images)``.
        """
        normalized_mode = mode.lower()
        if normalized_mode not in MODES:
            raise SearchError(f"Mode inconnu : {mode}. Modes possibles : {', '.join(MODES)}.")
        if not 0.0 <= float(alpha) <= 1.0:
            raise SearchError("Le poids alpha doit être compris entre 0 et 1.")
        queries = normalize_rows(query_embeddings)
        if queries.shape[0] == 0:
            raise SearchError("Aucune requête à évaluer.")

        if normalized_mode == "blip":
            records = [
                record for record in self.records_sorted() if record.id in self.caption_embeddings
            ]
            if not records:
                raise SearchError(
                    "Aucune description BLIP indexée. Générez d'abord les descriptions "
                    "dans l'onglet « Décrire (BLIP) »."
                )
            matrix = np.stack([self.caption_embeddings[record.id] for record in records])
            if matrix.shape[1] != queries.shape[1]:
                raise ModelMismatchError(
                    "Dimension des embeddings de légendes incompatible avec la requête CLIP."
                )
            return [record.id for record in records], (queries @ matrix.T).astype(np.float32)

        records = self._embedded_records()
        if not records:
            raise SearchError("Aucune image encodée avec CLIP. Importez puis encodez des images.")
        image_matrix = np.stack([self.embeddings[record.id] for record in records])
        if image_matrix.shape[1] != queries.shape[1]:
            raise ModelMismatchError(
                "Dimension des embeddings d'images incompatible avec la requête CLIP."
            )
        image_scores = (queries @ image_matrix.T).astype(np.float32)
        if normalized_mode == "clip":
            return [record.id for record in records], image_scores

        caption_scores = image_scores.copy()
        for column, record in enumerate(records):
            caption_vector = self.caption_embeddings.get(record.id)
            if caption_vector is not None:
                if caption_vector.shape[0] != queries.shape[1]:
                    raise ModelMismatchError(
                        "Dimension des embeddings de légendes incompatible avec la requête CLIP."
                    )
                caption_scores[:, column] = queries @ caption_vector
        weight = float(alpha)
        hybrid_scores = weight * image_scores + (1.0 - weight) * caption_scores
        return [record.id for record in records], hybrid_scores.astype(np.float32)

    def search(
        self,
        query: str,
        encoder: ImageEncoder,
        *,
        mode: str = "clip",
        top_k: int = 5,
        alpha: float = 0.6,
    ) -> list[SearchResult]:
        """Recherche les images les plus proches d'une requête textuelle."""
        text = query.strip()
        if not text:
            raise SearchError("La requête textuelle est vide.")
        if top_k < 1:
            raise SearchError("Le nombre de résultats doit être supérieur ou égal à 1.")
        if not self.records:
            raise SearchError("La bibliothèque est vide. Importez des images d'abord.")
        self._check_encoder_model(encoder)
        if mode.lower() in ("blip", "hybrid") and any(
            record.caption for record in self.records.values()
        ):
            self.ensure_caption_embeddings(encoder)
        query_matrix = normalize_rows(encoder.encode_texts([text]))
        ids, scores = self.ranked_scores(query_matrix, mode=mode, alpha=alpha)
        row = scores[0]
        query_vector = query_matrix[0]
        order = sorted(
            range(len(ids)),
            key=lambda index: (
                -float(row[index]),
                self.records[ids[index]].filename.lower(),
                ids[index],
            ),
        )
        results: list[SearchResult] = []
        for rank, column in enumerate(order[:top_k], start=1):
            record = self.records[ids[column]]
            image_vector = self.embeddings.get(record.id)
            caption_vector = self.caption_embeddings.get(record.id)
            results.append(
                SearchResult(
                    rank=rank,
                    record=record,
                    score=float(row[column]),
                    clip_score=(
                        float(image_vector @ query_vector) if image_vector is not None else None
                    ),
                    caption_score=(
                        float(caption_vector @ query_vector) if caption_vector is not None else None
                    ),
                )
            )
        return results


_SAFE_FILENAME = re.compile(r"[^A-Za-z0-9._-]+")


def safe_filename(name: str) -> str:
    """Nettoie un nom de fichier pour un affichage ou un export."""
    cleaned = _SAFE_FILENAME.sub("_", Path(name).name).strip("._")
    return cleaned or "image"
