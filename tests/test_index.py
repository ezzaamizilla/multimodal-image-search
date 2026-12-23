"""Tests de la bibliothèque d'images, de la persistance et des trois modes de recherche."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from clipsearch.index import (
    ImageIndex,
    ModelMismatchError,
    SearchError,
    iter_image_files,
    safe_filename,
)
from tests.conftest import FakeCaptioner, FakeEncoder, image_bytes, make_image


def _index_ids(index: ImageIndex) -> list[str]:
    return [record_id for record_id in index.records]


# --------------------------------------------------------------------------- import


def test_add_paths_imports_and_copies(index: ImageIndex, colors_dir: Path) -> None:
    report = index.add_paths([colors_dir / "red.png", colors_dir / "green.png"])
    assert report.added_count == 2
    assert report.errors == []
    stats = index.stats()
    assert stats.total == 2
    assert stats.embedded == 0
    assert stats.embedding_dim is None
    for record in index.records.values():
        assert record.width == 32
        assert record.height == 24
        assert index.record_path(record).exists()
        assert index.record_path(record).read_bytes() == (colors_dir / record.filename).read_bytes()
    assert index.metadata_path.exists()
    assert not index.embeddings_path.exists()


def test_duplicate_detection_by_content(
    index: ImageIndex, tmp_path: Path, colors_dir: Path
) -> None:
    first = index.add_paths([colors_dir / "red.png"])
    # Copie sous un autre nom : même contenu => doublon
    copy = tmp_path / "copie_rouge.png"
    copy.write_bytes((colors_dir / "red.png").read_bytes())
    second = index.add_paths([copy])
    assert first.added_count == 1
    assert second.added_count == 0
    assert second.duplicate_count == 1
    assert index.stats().total == 1


def test_duplicate_updates_missing_metadata(index: ImageIndex, colors_dir: Path) -> None:
    index.add_paths([colors_dir / "red.png"])
    report = index.add_paths([colors_dir / "red.png"], source_id="red", title="Rouge")
    assert report.duplicate_count == 1
    record = index.records_sorted()[0]
    assert record.source_id == "red"
    assert record.title == "Rouge"


def test_invalid_files_are_reported(index: ImageIndex, tmp_path: Path) -> None:
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"ceci n'est pas une image")
    fake_image = tmp_path / "faux.txt"
    fake_image.write_bytes(b"texte")
    report = index.add_paths([broken, fake_image, tmp_path / "absent.png"])
    assert report.added_count == 0
    assert len(report.errors) == 3
    assert index.stats().total == 0


def test_add_uploads(index: ImageIndex) -> None:
    payload = image_bytes((200, 30, 30))
    report = index.add_uploads([("photo_rouge.png", payload), ("photo_rouge_bis.png", payload)])
    assert report.added_count == 1
    assert report.duplicate_count == 1
    record = index.records_sorted()[0]
    assert record.filename == "photo_rouge.png"
    assert index.record_path(record).exists()


def test_add_uploads_rejects_empty(index: ImageIndex) -> None:
    report = index.add_uploads([("vide.png", b"")])
    assert report.added_count == 0
    assert len(report.errors) == 1


def test_add_uploads_with_unsupported_format(index: ImageIndex) -> None:
    from io import BytesIO

    buffer = BytesIO()
    make_image((1, 2, 3)).save(buffer, format="TIFF")
    report = index.add_uploads([("photo.tiff", buffer.getvalue())])
    assert report.added_count == 0
    assert "non pris en charge" in report.errors[0]


def test_iter_image_files_filters_and_sorts(tmp_path: Path, colors_dir: Path) -> None:
    (colors_dir / "note.txt").write_text("pas une image", encoding="utf-8")
    nested = colors_dir / "sous_dossier"
    nested.mkdir()
    make_image((1, 1, 1)).save(nested / "autre.jpg")
    files = iter_image_files(colors_dir)
    # Tri par chemin complet : les fichiers du sous-dossier viennent après ceux du dossier
    assert [path.name for path in files] == ["blue.png", "green.png", "red.png", "autre.jpg"]
    flat = iter_image_files(colors_dir, recursive=False)
    assert [path.name for path in flat] == ["blue.png", "green.png", "red.png"]


def test_iter_image_files_errors(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        iter_image_files(tmp_path / "absent")
    not_dir = tmp_path / "fichier.txt"
    not_dir.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        iter_image_files(not_dir)


def test_safe_filename() -> None:
    assert safe_filename("mon image (1).jpg") == "mon_image_1_.jpg"
    assert safe_filename("../../secret.png") == "secret.png"
    assert safe_filename("...") == "image"


# --------------------------------------------------------------------------- persistance


def test_save_and_reload_roundtrip(populated_index: ImageIndex) -> None:
    reloaded = ImageIndex(populated_index.index_dir, populated_index.library_dir).load()
    assert len(reloaded.records) == 3
    assert reloaded.embedding_model_id == "fake/clip-test"
    assert set(reloaded.embeddings) == set(reloaded.records)
    assert set(reloaded.caption_embeddings) == set(reloaded.records)
    stats = reloaded.stats()
    assert stats.total == 3
    assert stats.embedded == 3
    assert stats.captioned == 3
    assert stats.caption_embedded == 3
    assert stats.embedding_dim == 4
    assert stats.pending_embeddings == 0
    assert stats.pending_captions == 0
    for record in reloaded.records.values():
        assert record.caption and record.caption.endswith("background")
        assert record.embedding_dim == 4
        assert record.caption_model == "fake/blip-test"
        assert record.caption_generated_at
        assert reloaded.embeddings[record.id].dtype == np.float32
        assert np.linalg.norm(reloaded.embeddings[record.id]) == pytest.approx(1.0, abs=1e-5)


def test_load_is_tolerant_to_missing_files(tmp_path: Path) -> None:
    index = ImageIndex(tmp_path / "absent_index", tmp_path / "absent_library").load()
    assert index.records == {}
    assert index.stats().total == 0
    assert index.embedding_model_id is None


def test_remove_and_clear(populated_index: ImageIndex) -> None:
    record = populated_index.records_sorted()[0]
    path = populated_index.record_path(record)
    assert populated_index.remove(record.id) is True
    assert populated_index.remove(record.id) is False
    assert not path.exists()
    assert populated_index.stats().total == 2
    assert record.id not in populated_index.embeddings
    assert record.id not in populated_index.caption_embeddings

    remaining = [populated_index.record_path(item) for item in populated_index.records.values()]
    assert populated_index.clear() == 2
    assert populated_index.stats().total == 0
    assert populated_index.embedding_model_id is None
    assert all(not item.exists() for item in remaining)
    reloaded = ImageIndex(populated_index.index_dir, populated_index.library_dir).load()
    assert reloaded.records == {}


# --------------------------------------------------------------------------- modèles


def test_embed_pending_batches_and_progress(index: ImageIndex, colors_dir: Path) -> None:
    index.add_paths([colors_dir / "red.png", colors_dir / "green.png", colors_dir / "blue.png"])
    encoder = FakeEncoder(batch_size=2)
    steps: list[tuple[int, int]] = []
    count = index.embed_pending(encoder, lambda done, total: steps.append((done, total)))
    assert count == 3
    assert steps == [(2, 3), (3, 3)]
    assert encoder.image_calls == 2
    assert index.embed_pending(encoder) == 0
    assert encoder.image_calls == 2
    assert index.embedding_model_id == "fake/clip-test"
    stats = index.stats()
    assert stats.embedded == 3
    assert stats.embedding_dim == 4
    assert index.missing_embedding_ids() == []


def test_embed_pending_model_mismatch(populated_index: ImageIndex, colors_dir: Path) -> None:
    removed = populated_index.records_sorted()[0]
    populated_index.remove(removed.id)
    # L'image réimportée n'a plus d'embedding, mais l'index reste lié à "fake/clip-test"
    populated_index.add_paths([colors_dir / removed.filename])
    other = FakeEncoder(model_id="autre/clip")
    with pytest.raises(ModelMismatchError, match="autre/clip"):
        populated_index.embed_pending(other)


def test_ensure_caption_embeddings_checks_model(populated_index: ImageIndex) -> None:
    # On retire un vecteur de légende pour qu'il reste du travail à faire
    populated_index.caption_embeddings.pop(next(iter(populated_index.caption_embeddings)))
    other = FakeEncoder(model_id="autre/clip")
    with pytest.raises(ModelMismatchError):
        populated_index.ensure_caption_embeddings(other)


def test_caption_missing_is_incremental(index: ImageIndex, colors_dir: Path) -> None:
    index.add_paths([colors_dir / "red.png", colors_dir / "blue.png"])
    captioner = FakeCaptioner(batch_size=1)
    steps: list[tuple[int, int]] = []
    count = index.caption_missing(captioner, lambda done, total: steps.append((done, total)))
    assert count == 2
    assert steps == [(1, 2), (2, 2)]
    assert captioner.calls == 2
    assert index.caption_missing(captioner) == 0
    assert index.stats().captioned == 2
    assert index.stats().caption_embedded == 0


def test_pending_tasks_can_be_restricted_to_ids(index: ImageIndex, colors_dir: Path) -> None:
    index.add_paths([colors_dir / "red.png", colors_dir / "green.png", colors_dir / "blue.png"])
    by_name = {record.filename: record.id for record in index.records.values()}
    red_id = by_name["red.png"]
    encoder = FakeEncoder(batch_size=1)
    assert index.embed_pending(encoder, record_ids=[red_id]) == 1
    assert index.missing_embedding_ids() == [by_name["blue.png"], by_name["green.png"]]
    assert index.embed_pending(encoder) == 2
    assert index.caption_missing(FakeCaptioner(), record_ids=[red_id]) == 1
    assert index.missing_caption_ids() == [by_name["blue.png"], by_name["green.png"]]
    assert index.ensure_caption_embeddings(encoder, record_ids=[red_id]) == 1
    assert index.stats().caption_embedded == 1


def test_captioner_wrong_count_raises(index: ImageIndex, colors_dir: Path) -> None:
    class BrokenCaptioner(FakeCaptioner):
        def caption_batch(self, images):  # type: ignore[override]
            return ["seulement une légende"]

    index.add_paths([colors_dir / "red.png", colors_dir / "blue.png"])
    with pytest.raises(RuntimeError, match="légendes"):
        index.caption_missing(BrokenCaptioner())


# --------------------------------------------------------------------------- recherche


def _first_key(results) -> str:
    return results[0].record.source_id or Path(results[0].record.filename).stem


def test_search_clip_direct(populated_index: ImageIndex) -> None:
    encoder = FakeEncoder()
    results = populated_index.search("a green object", encoder, mode="clip", top_k=3)
    assert [result.rank for result in results] == [1, 2, 3]
    assert _first_key(results) == "green"
    assert results[0].score > results[1].score
    assert results[0].clip_score == pytest.approx(results[0].score, abs=1e-6)
    assert results[0].caption_score is not None


def test_search_blip_uses_caption_embeddings(
    populated_index: ImageIndex, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoder = FakeEncoder()
    results = populated_index.search("a blue image", encoder, mode="blip", top_k=3)
    assert _first_key(results) == "blue"
    assert results[0].caption_score == pytest.approx(results[0].score, abs=1e-6)
    assert results[0].clip_score is not None


def test_search_hybrid_alpha_extremes(populated_index: ImageIndex) -> None:
    encoder = FakeEncoder()
    ids, image_only = populated_index.ranked_scores(
        encoder.encode_texts(["a red object"]), mode="clip"
    )
    _, captions_only = populated_index.ranked_scores(
        encoder.encode_texts(["a red object"]), mode="blip"
    )
    _, hybrid_clip = populated_index.ranked_scores(
        encoder.encode_texts(["a red object"]), mode="hybrid", alpha=1.0
    )
    _, hybrid_blip = populated_index.ranked_scores(
        encoder.encode_texts(["a red object"]), mode="hybrid", alpha=0.0
    )
    assert ids  # les trois images sont classées
    np.testing.assert_allclose(hybrid_clip, image_only, atol=1e-6)
    np.testing.assert_allclose(hybrid_blip, captions_only, atol=1e-6)

    _, hybrid = populated_index.ranked_scores(
        encoder.encode_texts(["a red object"]), mode="hybrid", alpha=0.6
    )
    np.testing.assert_allclose(hybrid, 0.6 * image_only + 0.4 * captions_only, atol=1e-5)


def test_search_hybrid_without_captions_falls_back_on_clip(populated_index: ImageIndex) -> None:
    fresh = ImageIndex(populated_index.index_dir, populated_index.library_dir)
    fresh.records = {}
    fresh.embeddings = dict(populated_index.embeddings)
    fresh.caption_embeddings = {}
    fresh.records = dict(populated_index.records)
    fresh.embedding_model_id = populated_index.embedding_model_id
    encoder = FakeEncoder()
    _, clip_scores = fresh.ranked_scores(encoder.encode_texts(["red"]), mode="clip")
    _, hybrid_scores = fresh.ranked_scores(encoder.encode_texts(["red"]), mode="hybrid")
    np.testing.assert_allclose(hybrid_scores, clip_scores, atol=1e-6)


def test_search_auto_embeds_missing_caption_vectors(index: ImageIndex, colors_dir: Path) -> None:
    index.add_paths([colors_dir / "red.png", colors_dir / "green.png"])
    encoder = FakeEncoder()
    index.embed_pending(encoder)
    index.caption_missing(FakeCaptioner())
    assert index.stats().caption_embedded == 0
    results = index.search("a red object", encoder, mode="blip", top_k=2)
    assert results[0].record.source_id is None
    assert index.stats().caption_embedded == 2


def test_search_errors(populated_index: ImageIndex, tmp_path: Path) -> None:
    encoder = FakeEncoder()
    with pytest.raises(SearchError, match="vide"):
        populated_index.search("   ", encoder)
    with pytest.raises(SearchError, match="supérieur ou égal"):
        populated_index.search("red", encoder, top_k=0)
    with pytest.raises(SearchError, match="inconnu"):
        populated_index.search("red", encoder, mode="magique")
    with pytest.raises(SearchError, match="alpha"):
        populated_index.search("red", encoder, mode="hybrid", alpha=1.5)
    empty = ImageIndex(tmp_path / "vide" / "index", tmp_path / "vide" / "library")
    with pytest.raises(SearchError, match="vide"):
        empty.search("red", encoder)
    with pytest.raises(SearchError, match="Aucune image encodée"):
        empty.ranked_scores(encoder.encode_texts(["red"]), mode="clip")


def test_search_blip_requires_captions(index: ImageIndex, colors_dir: Path) -> None:
    index.add_paths([colors_dir / "red.png"])
    encoder = FakeEncoder()
    index.embed_pending(encoder)
    with pytest.raises(SearchError, match="description BLIP"):
        index.search("red", encoder, mode="blip")


def test_search_rejects_other_encoder_model(populated_index: ImageIndex) -> None:
    with pytest.raises(ModelMismatchError):
        populated_index.search("red", FakeEncoder(model_id="autre/clip"))


def test_search_top_k_limit(populated_index: ImageIndex) -> None:
    results = populated_index.search("red", FakeEncoder(), top_k=10)
    assert len(results) == 3
    assert [result.rank for result in results] == [1, 2, 3]


def test_ranked_scores_empty_queries(populated_index: ImageIndex) -> None:
    with pytest.raises(SearchError, match="Aucune requête"):
        populated_index.ranked_scores(np.zeros((0, 4), dtype=np.float32))


def test_ranked_scores_dimension_mismatch(populated_index: ImageIndex) -> None:
    with pytest.raises(ModelMismatchError, match="incompatible"):
        populated_index.ranked_scores(np.ones((1, 8), dtype=np.float32), mode="clip")
