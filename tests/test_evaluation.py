"""Tests des métriques de classement et de qualité des légendes."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from clipsearch.dataset import Manifest, import_manifest
from clipsearch.evaluation import (
    compute_metrics,
    evaluate_captions,
    evaluate_retrieval,
    lcs_length,
    ndcg_at_k,
    ranking_key,
    recall_at_k,
    reciprocal_rank,
    rouge_l_f1,
    run_benchmark,
    subset_for_manifest,
    token_f1,
    tokenize,
)
from clipsearch.index import ImageIndex
from tests.conftest import FakeCaptioner, FakeEncoder, make_image


def test_tokenize_removes_stopwords_and_short_tokens() -> None:
    assert tokenize("A red bus in the city, with 2 wheels!") == [
        "red",
        "bus",
        "city",
        "2",
        "wheels",
    ]
    assert tokenize("") == []
    assert tokenize("the of and") == []


def test_lcs_length() -> None:
    assert lcs_length(["a", "b", "c"], ["a", "c"]) == 2
    assert lcs_length([], ["a"]) == 0
    assert lcs_length(["x"], ["y"]) == 0


def test_rouge_l_f1() -> None:
    reference = "a red double-decker bus on a street"
    assert rouge_l_f1(reference, reference) == pytest.approx(1.0)
    # candidat = "red bus street" (3 mots), référence = red double decker bus street (5 mots)
    score = rouge_l_f1("red bus street", reference)
    expected = 2 * (3 / 3) * (3 / 5) / (3 / 3 + 3 / 5)
    assert score == pytest.approx(expected)
    assert rouge_l_f1("", reference) == 0.0
    assert rouge_l_f1("completely different", reference) == 0.0


def test_token_f1_uses_overlap_counts() -> None:
    assert token_f1("a red bus", "a red bus") == pytest.approx(1.0)
    # candidat : 3 tokens (red red bus) ; référence : 2 tokens (red bus) ; overlap = 2
    score = token_f1("red red bus", "red bus")
    assert score == pytest.approx(2 * (2 / 3) * (2 / 2) / (2 / 3 + 2 / 2))
    assert token_f1("", "red bus") == 0.0
    assert token_f1("blue", "red") == 0.0


def test_recall_at_k() -> None:
    ranked = ["a", "b", "c", "d"]
    relevant = {"b", "d"}
    assert recall_at_k(ranked, relevant, 1) == 0.0
    assert recall_at_k(ranked, relevant, 2) == 0.5
    assert recall_at_k(ranked, relevant, 4) == 1.0
    assert recall_at_k(ranked, set(), 3) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a", "b", "c"], {"a"}) == 1.0
    assert reciprocal_rank(["a", "b", "c"], {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["a", "b", "c"], {"z"}) == 0.0


def test_ndcg_at_k() -> None:
    assert ndcg_at_k(["a", "b"], {"b"}, 5) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k(["b", "a"], {"b"}, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "a"], {"a", "b"}, 5) == 1.0
    assert ndcg_at_k(["x", "b", "a"], {"a", "b"}, 5) == pytest.approx(
        (1 / math.log2(3) + 1 / math.log2(4)) / (1 + 1 / math.log2(3))
    )
    assert ndcg_at_k(["a"], set(), 5) == 0.0


def test_compute_metrics_aggregates() -> None:
    metrics = compute_metrics(
        [["a", "b", "c"], ["x", "y", "a"]],
        [{"a"}, {"a"}],
        k_values=(1, 3),
    )
    assert metrics["recall@1"] == pytest.approx(0.5)
    assert metrics["recall@3"] == pytest.approx(1.0)
    assert metrics["mrr"] == pytest.approx((1.0 + 1 / 3) / 2)
    assert metrics["ndcg@5"] == pytest.approx((1.0 + 1 / math.log2(4)) / 2)
    empty = compute_metrics([], [], k_values=(1, 3, 5))
    assert empty == {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0, "ndcg@5": 0.0}


def test_compute_metrics_length_mismatch() -> None:
    with pytest.raises(ValueError):
        compute_metrics([["a"]], [])


def test_ranking_key_prefers_source_id() -> None:
    from clipsearch.index import ImageRecord

    record = ImageRecord(
        id="abc",
        filename="photo.jpg",
        stored_name="abc.jpg",
        sha256="0" * 64,
        size_bytes=1,
        width=1,
        height=1,
        added_at="2026-01-01T00:00:00+00:00",
        source_id="giraffe",
    )
    assert ranking_key(record) == "giraffe"
    record.source_id = None
    assert ranking_key(record) == "photo"
    assert make_image((0, 0, 0)).size == (32, 24)  # fixture importée pour les autres tests


def test_evaluate_captions(populated_index: ImageIndex, manifest: Manifest) -> None:
    import_manifest(populated_index, manifest)
    populated_index.embed_pending(FakeEncoder())
    populated_index.caption_missing(FakeCaptioner())
    result = evaluate_captions(populated_index, manifest)
    assert result["images_evaluated"] == 3
    assert result["images_missing"] == 0
    assert 0.0 < result["rouge_l_f1"] <= 1.0
    assert 0.0 < result["token_f1"] <= 1.0
    assert {item["id"] for item in result["per_image"]} == {"red", "green", "blue"}
    red = next(item for item in result["per_image"] if item["id"] == "red")
    assert red["caption"] == "a red object on a white background"
    assert red["reference"] == "a red object"
    # 2 mots communs sur 4 dans la légende produite et 2 dans la référence
    expected_f1 = 2 * (2 / 4) * (2 / 2) / (2 / 4 + 2 / 2)
    assert red["rouge_l_f1"] == pytest.approx(expected_f1, abs=1e-4)
    assert red["token_f1"] == pytest.approx(expected_f1, abs=1e-4)


def test_evaluate_captions_missing(index: ImageIndex, manifest: Manifest) -> None:
    import_manifest(index, manifest)
    result = evaluate_captions(index, manifest)
    assert result["images_evaluated"] == 0
    assert result["images_missing"] == 3
    assert result["rouge_l_f1"] == 0.0


def _prepare(index: ImageIndex, manifest: Manifest) -> None:
    import_manifest(index, manifest)
    encoder = FakeEncoder()
    index.embed_pending(encoder)
    index.caption_missing(FakeCaptioner())
    index.ensure_caption_embeddings(encoder)


def test_evaluate_retrieval_all_methods(populated_index: ImageIndex, manifest: Manifest) -> None:
    _prepare(populated_index, manifest)
    encoder = FakeEncoder()
    results = evaluate_retrieval(populated_index, encoder, manifest, alpha=0.6)
    assert set(results) == {"clip", "blip", "hybrid"}
    for method in ("clip", "blip", "hybrid"):
        block = results[method]
        assert block["available"] is True
        assert block["error"] is None
        assert block["eligible_images"] == 3
        assert len(block["per_query"]) == 3
        assert block["metrics"]["recall@1"] == pytest.approx(1.0)
        assert block["metrics"]["mrr"] == pytest.approx(1.0)
        assert block["metrics"]["ndcg@5"] == pytest.approx(1.0)
    assert results["hybrid"]["label"] == "Hybride (α = 0.60)"
    first = results["clip"]["per_query"][0]
    assert first["query"] == "a red object"
    assert first["top"][0] == "red"
    assert first["first_relevant_rank"] == 1
    assert first["reciprocal_rank"] == 1.0
    assert first["recall"] == {"1": 1.0, "3": 1.0, "5": 1.0}


def test_evaluate_retrieval_blip_unavailable(index: ImageIndex, manifest: Manifest) -> None:
    import_manifest(index, manifest)
    index.embed_pending(FakeEncoder())
    results = evaluate_retrieval(index, FakeEncoder(), manifest)
    assert results["clip"]["available"] is True
    assert results["blip"]["available"] is False
    assert "description BLIP" in results["blip"]["error"]
    # Hybride sans légendes : se comporte comme CLIP (poids reporté sur l'image)
    assert results["hybrid"]["available"] is True
    assert results["hybrid"]["metrics"]["recall@1"] == results["clip"]["metrics"]["recall@1"]


def test_run_benchmark_report(populated_index: ImageIndex, manifest: Manifest) -> None:
    _prepare(populated_index, manifest)
    report = run_benchmark(populated_index, FakeEncoder(), manifest, alpha=0.5)
    assert report["alpha"] == 0.5
    assert report["clip_model"] == "fake/clip-test"
    assert report["query_count"] == 3
    assert report["image_count"] == 3
    assert report["k_values"] == [1, 3, 5]
    assert report["captions"]["images_evaluated"] == 3
    assert report["methods"]["hybrid"]["label"] == "Hybride (α = 0.50)"
    assert report["generated_at"].endswith("+00:00")


def test_run_benchmark_rejects_bad_alpha(populated_index: ImageIndex, manifest: Manifest) -> None:
    with pytest.raises(ValueError, match="alpha"):
        run_benchmark(populated_index, FakeEncoder(), manifest, alpha=-0.1)


def test_default_alpha_is_six_tenths(populated_index: ImageIndex, manifest: Manifest) -> None:
    _prepare(populated_index, manifest)
    report = run_benchmark(populated_index, FakeEncoder(), manifest)
    assert report["alpha"] == 0.6


def test_subset_for_manifest_isolates_evaluation(
    index: ImageIndex, manifest: Manifest, tmp_path: Path
) -> None:
    import_manifest(index, manifest)
    extra_dir = tmp_path / "extra"
    extra_dir.mkdir()
    make_image((210, 210, 20)).save(extra_dir / "extra.png")
    index.add_paths([extra_dir / "extra.png"])
    encoder = FakeEncoder()
    index.embed_pending(encoder)
    index.caption_missing(FakeCaptioner())
    index.ensure_caption_embeddings(encoder)
    index.save()
    assert index.stats().total == 4
    metadata_before = index.metadata_path.read_text(encoding="utf-8")

    subset = subset_for_manifest(index, manifest)
    assert subset.stats().total == 3
    # Une légende du sous-ensemble non encodée ne doit pas être écrite sur le disque
    subset.caption_embeddings.pop(next(iter(subset.caption_embeddings)))
    report = run_benchmark(subset, encoder, manifest)
    assert report["image_count"] == 3
    for block in report["methods"].values():
        assert block["eligible_images"] == 3
    assert index.metadata_path.read_text(encoding="utf-8") == metadata_before
    reloaded = ImageIndex(index.index_dir, index.library_dir).load()
    assert reloaded.stats().total == 4
