"""Jeu de démonstration étiqueté (manifeste JSON) et import associé."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from clipsearch.index import AddReport, ImageIndex


class ManifestError(ValueError):
    """Manifeste invalide ou incomplet."""


@dataclass(frozen=True)
class ManifestImage:
    id: str
    file: str
    title: str
    reference_captions: tuple[str, ...]
    credit: str | None = None
    source_url: str | None = None


@dataclass(frozen=True)
class ManifestQuery:
    query: str
    relevant: tuple[str, ...]
    category: str | None = None


@dataclass(frozen=True)
class Manifest:
    name: str
    description: str
    path: Path
    images: tuple[ManifestImage, ...]
    queries: tuple[ManifestQuery, ...]

    @property
    def root(self) -> Path:
        return self.path.parent

    def image_path(self, image: ManifestImage) -> Path:
        return (self.root / image.file).resolve()

    @classmethod
    def load(cls, path: Path | str) -> Manifest:
        manifest_path = Path(path)
        if not manifest_path.exists():
            raise ManifestError(f"Manifeste introuvable : {manifest_path}")
        try:
            payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ManifestError(f"JSON invalide dans {manifest_path} : {exc}") from exc

        raw_images = payload.get("images") or []
        raw_queries = payload.get("queries") or []
        if not raw_images:
            raise ManifestError("Le manifeste ne contient aucune image.")
        if not raw_queries:
            raise ManifestError("Le manifeste ne contient aucune requête.")

        images: list[ManifestImage] = []
        seen: set[str] = set()
        for item in raw_images:
            image_id = str(item.get("id", "")).strip()
            if not image_id or image_id in seen:
                raise ManifestError(f"Identifiant d'image vide ou dupliqué : {image_id!r}")
            seen.add(image_id)
            captions = tuple(
                str(caption).strip()
                for caption in item.get("reference_captions", [])
                if str(caption).strip()
            )
            if not captions:
                raise ManifestError(f"Image {image_id!r} sans reference_captions.")
            image = ManifestImage(
                id=image_id,
                file=str(item.get("file", "")),
                title=str(item.get("title", image_id)),
                reference_captions=captions,
                credit=item.get("credit"),
                source_url=item.get("source_url"),
            )
            if not image.file or not (manifest_path.parent / image.file).exists():
                raise ManifestError(f"Fichier d'image introuvable pour {image_id!r}.")
            images.append(image)

        queries: list[ManifestQuery] = []
        for item in raw_queries:
            query = str(item.get("query", "")).strip()
            relevant = tuple(str(value) for value in item.get("relevant", []))
            if not query:
                raise ManifestError("Requête vide dans le manifeste.")
            if not relevant:
                raise ManifestError(f"La requête {query!r} n'a aucune image pertinente.")
            unknown = [value for value in relevant if value not in seen]
            if unknown:
                raise ManifestError(
                    f"La requête {query!r} référence des images inconnues : {unknown}"
                )
            queries.append(
                ManifestQuery(
                    query=query,
                    relevant=relevant,
                    category=item.get("category"),
                )
            )

        return cls(
            name=str(payload.get("name", manifest_path.stem)),
            description=str(payload.get("description", "")),
            path=manifest_path.resolve(),
            images=tuple(images),
            queries=tuple(queries),
        )


def import_manifest(index: ImageIndex, manifest: Manifest) -> AddReport:
    """Ajoute les images du manifeste à l'index, avec leur identifiant d'évaluation."""
    report = AddReport()
    for image in manifest.images:
        partial = index.add_paths(
            [manifest.image_path(image)],
            source_id=image.id,
            title=image.title,
        )
        report.merge(partial)
    return report
