"""Tests du manifeste étiqueté et de son import dans l'index."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from clipsearch.dataset import Manifest, ManifestError, import_manifest
from clipsearch.index import ImageIndex


def _write_manifest(tmp_path: Path, payload: object) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def test_manifest_loads(manifest: Manifest) -> None:
    assert manifest.name == "Jeu de test"
    assert len(manifest.images) == 3
    assert len(manifest.queries) == 3
    assert manifest.images[0].id == "red"
    assert manifest.image_path(manifest.images[0]).exists()
    assert manifest.image_path(manifest.images[0]).parent == manifest.root / "photos"
    assert manifest.queries[0].relevant == ("red",)
    assert manifest.queries[0].category == "couleur"


def test_manifest_samples_file_is_valid() -> None:
    path = Path(__file__).resolve().parents[1] / "data" / "samples" / "manifest.json"
    manifest = Manifest.load(path)
    assert len(manifest.images) == 12
    assert len(manifest.queries) == 18
    ids = {image.id for image in manifest.images}
    for query in manifest.queries:
        assert set(query.relevant) <= ids
        assert query.query.isascii(), "les requêtes du benchmark sont en anglais"
    for image in manifest.images:
        assert manifest.image_path(image).exists()
        assert len(image.reference_captions) >= 2


def test_manifest_missing_file(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="introuvable"):
        Manifest.load(tmp_path / "absent.json")


def test_manifest_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "manifest.json"
    path.write_text("{pas du json", encoding="utf-8")
    with pytest.raises(ManifestError, match="JSON invalide"):
        Manifest.load(path)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"images": [], "queries": [{"query": "x", "relevant": ["a"]}]}, "aucune image"),
        (
            {"images": [{"id": "a", "file": "a.png", "reference_captions": ["x"]}], "queries": []},
            "aucune requête",
        ),
        (
            {
                "images": [
                    {"id": "a", "file": "absent.png", "reference_captions": ["x"]},
                ],
                "queries": [{"query": "x", "relevant": ["a"]}],
            },
            "introuvable",
        ),
        (
            {
                "images": [
                    {"id": "a", "file": "present.png", "reference_captions": []},
                ],
                "queries": [{"query": "x", "relevant": ["a"]}],
            },
            "reference_captions",
        ),
        (
            {
                "images": [
                    {"id": "a", "file": "present.png", "reference_captions": ["x"]},
                    {"id": "a", "file": "present.png", "reference_captions": ["y"]},
                ],
                "queries": [{"query": "x", "relevant": ["a"]}],
            },
            "dupliqué",
        ),
        (
            {
                "images": [
                    {"id": "a", "file": "present.png", "reference_captions": ["x"]},
                ],
                "queries": [{"query": "x", "relevant": ["inconnue"]}],
            },
            "inconnues",
        ),
        (
            {
                "images": [
                    {"id": "a", "file": "present.png", "reference_captions": ["x"]},
                ],
                "queries": [{"query": "  ", "relevant": ["a"]}],
            },
            "Requête vide",
        ),
        (
            {
                "images": [
                    {"id": "a", "file": "present.png", "reference_captions": ["x"]},
                ],
                "queries": [{"query": "x", "relevant": []}],
            },
            "aucune image pertinente",
        ),
    ],
)
def test_manifest_validation_errors(tmp_path: Path, payload: dict, message: str) -> None:
    (tmp_path / "present.png").write_bytes(b"peu importe")
    path = _write_manifest(tmp_path, payload)
    with pytest.raises(ManifestError, match=message):
        Manifest.load(path)


def test_import_manifest_is_idempotent(index: ImageIndex, manifest: Manifest) -> None:
    first = import_manifest(index, manifest)
    assert first.added_count == 3
    assert first.errors == []
    by_source = {record.source_id: record for record in index.records.values()}
    assert set(by_source) == {"red", "green", "blue"}
    assert by_source["red"].title == "Rouge"

    second = import_manifest(index, manifest)
    assert second.added_count == 0
    assert second.duplicate_count == 3
    assert index.stats().total == 3
