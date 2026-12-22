"""Mesure de la pertinence : Recall@K, MRR, nDCG et qualité des légendes."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from clipsearch.dataset import Manifest
from clipsearch.index import ImageIndex, ImageRecord, ModelMismatchError, SearchError
from clipsearch.models import ImageEncoder, normalize_rows

METHODS = ("clip", "blip", "hybrid")

STOPWORDS = frozenset(
    [
        "a",
        "an",
        "the",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "with",
        "and",
        "or",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "this",
        "that",
        "these",
        "those",
        "it",
        "its",
        "as",
        "by",
        "from",
        "into",
        "over",
        "under",
        "while",
        "near",
        "up",
        "down",
        "out",
        "off",
    ]
)


def tokenize(text: str) -> list[str]:
    """Découpe en mots minuscules et retire les mots vides anglais."""
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [
        token for token in tokens if token not in STOPWORDS and (len(token) > 1 or token.isdigit())
    ]


def lcs_length(left: Sequence[str], right: Sequence[str]) -> int:
    """Longueur de la plus longue sous-séquence commune (programmation dynamique)."""
    if not left or not right:
        return 0
    previous = [0] * (len(right) + 1)
    for token_left in left:
        current = [0]
        for index, token_right in enumerate(right, start=1):
            if token_left == token_right:
                current.append(previous[index - 1] + 1)
            else:
                current.append(max(previous[index], current[index - 1]))
        previous = current
    return previous[-1]


def rouge_l_f1(candidate: str, reference: str) -> float:
    """F1 de la plus longue sous-séquence commune sur les mots significatifs."""
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return 0.0
    common = lcs_length(candidate_tokens, reference_tokens)
    if common == 0:
        return 0.0
    precision = common / len(candidate_tokens)
    recall = common / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def token_f1(candidate: str, reference: str) -> float:
    """F1 sur les multi-ensembles de mots significatifs (chevauchement lexical)."""
    candidate_tokens = tokenize(candidate)
    reference_tokens = tokenize(reference)
    if not candidate_tokens or not reference_tokens:
        return 0.0
    overlap = sum((Counter(candidate_tokens) & Counter(reference_tokens)).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(reference_tokens)
    return 2 * precision * recall / (precision + recall)


def recall_at_k(ranked_keys: Sequence[str], relevant: set[str], k: int) -> float:
    """Fraction des images pertinentes présentes parmi les k premiers résultats."""
    if not relevant:
        return 0.0
    hits = sum(1 for key in ranked_keys[:k] if key in relevant)
    return hits / len(relevant)


def reciprocal_rank(ranked_keys: Sequence[str], relevant: set[str]) -> float:
    """Inverse du rang du premier résultat pertinent (0 si aucun)."""
    for position, key in enumerate(ranked_keys, start=1):
        if key in relevant:
            return 1.0 / position
    return 0.0


def ndcg_at_k(ranked_keys: Sequence[str], relevant: set[str], k: int) -> float:
    """nDCG@k avec une pertinence binaire."""
    if not relevant:
        return 0.0
    dcg = 0.0
    for position, key in enumerate(ranked_keys[:k], start=1):
        if key in relevant:
            dcg += 1.0 / math.log2(position + 1)
    ideal_hits = min(len(relevant), k)
    ideal = sum(1.0 / math.log2(position + 1) for position in range(1, ideal_hits + 1))
    return dcg / ideal if ideal else 0.0


def compute_metrics(
    rankings: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, float]:
    """Agrège Recall@K, MRR et nDCG@5 sur un ensemble de requêtes."""
    if len(rankings) != len(relevant_sets):
        raise ValueError("Chaque classement doit correspondre à un ensemble de pertinents.")
    if not rankings:
        return {
            **{f"recall@{k}": 0.0 for k in k_values},
            "mrr": 0.0,
            "ndcg@5": 0.0,
        }
    count = len(rankings)
    metrics: dict[str, float] = {}
    for k in k_values:
        metrics[f"recall@{k}"] = (
            sum(
                recall_at_k(ranked, relevant, k)
                for ranked, relevant in zip(rankings, relevant_sets, strict=True)
            )
            / count
        )
    metrics["mrr"] = (
        sum(
            reciprocal_rank(ranked, relevant)
            for ranked, relevant in zip(rankings, relevant_sets, strict=True)
        )
        / count
    )
    metrics["ndcg@5"] = (
        sum(
            ndcg_at_k(ranked, relevant, 5)
            for ranked, relevant in zip(rankings, relevant_sets, strict=True)
        )
        / count
    )
    return metrics


def ranking_key(record: ImageRecord) -> str:
    """Clé d'évaluation : identifiant du manifeste, sinon nom de fichier sans extension."""
    return record.source_id or Path(record.filename).stem


class _ManifestSubset(ImageIndex):
    """Sous-ensemble en mémoire : toute sauvegarde disque est neutralisée."""

    def save(self) -> None:
        return None


def subset_for_manifest(index: ImageIndex, manifest: Manifest) -> ImageIndex:
    """Vue limitée aux images du manifeste (si la bibliothèque en contient d'autres).

    L'index retourné partage les dossiers du projet mais n'écrit jamais sur le disque.
    """
    subset = _ManifestSubset(index.index_dir, index.library_dir)
    ids_by_source = {
        record.source_id: record.id for record in index.records.values() if record.source_id
    }
    keep = {ids_by_source[image.id] for image in manifest.images if image.id in ids_by_source}
    subset.records = {record_id: index.records[record_id] for record_id in keep}
    subset.embeddings = {
        record_id: vector for record_id, vector in index.embeddings.items() if record_id in keep
    }
    subset.caption_embeddings = {
        record_id: vector
        for record_id, vector in index.caption_embeddings.items()
        if record_id in keep
    }
    subset.embedding_model_id = index.embedding_model_id
    return subset


def evaluate_captions(index: ImageIndex, manifest: Manifest) -> dict[str, Any]:
    """Compare les légendes BLIP aux descriptions de référence du manifeste."""
    captions_by_key = {
        ranking_key(record): record.caption for record in index.records.values() if record.caption
    }
    per_image: list[dict[str, Any]] = []
    for image in manifest.images:
        candidate = captions_by_key.get(image.id)
        if not candidate:
            continue
        rouge = max(rouge_l_f1(candidate, ref) for ref in image.reference_captions)
        lexical = max(token_f1(candidate, ref) for ref in image.reference_captions)
        per_image.append(
            {
                "id": image.id,
                "title": image.title,
                "caption": candidate,
                "reference": image.reference_captions[0],
                "rouge_l_f1": round(rouge, 4),
                "token_f1": round(lexical, 4),
            }
        )
    count = len(per_image)
    return {
        "images_evaluated": count,
        "images_missing": len(manifest.images) - count,
        "rouge_l_f1": round(sum(item["rouge_l_f1"] for item in per_image) / count, 4)
        if count
        else 0.0,
        "token_f1": round(sum(item["token_f1"] for item in per_image) / count, 4) if count else 0.0,
        "per_image": per_image,
    }


def evaluate_retrieval(
    index: ImageIndex,
    encoder: ImageEncoder,
    manifest: Manifest,
    *,
    alpha: float = 0.6,
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, dict[str, Any]]:
    """Exécute le benchmark de recherche pour CLIP, BLIP et la fusion hybride."""
    query_embeddings = normalize_rows(
        encoder.encode_texts([query.query for query in manifest.queries])
    )
    if any(
        record.caption and record.id not in index.caption_embeddings
        for record in index.records.values()
    ):
        index.ensure_caption_embeddings(encoder)
    keys_by_id = {record_id: ranking_key(record) for record_id, record in index.records.items()}
    labels = {
        "clip": "CLIP direct",
        "blip": "Descriptions BLIP",
        "hybrid": f"Hybride (α = {alpha:.2f})",
    }
    results: dict[str, dict[str, Any]] = {}
    for method in METHODS:
        try:
            ids, scores = index.ranked_scores(query_embeddings, mode=method, alpha=alpha)
        except ModelMismatchError:
            raise
        except SearchError as exc:
            results[method] = {
                "available": False,
                "label": labels[method],
                "error": str(exc),
                "metrics": {},
                "per_query": [],
                "eligible_images": 0,
            }
            continue
        method_keys = [keys_by_id[record_id] for record_id in ids]
        rankings: list[list[str]] = []
        relevant_sets: list[set[str]] = []
        per_query: list[dict[str, Any]] = []
        for row, manifest_query in enumerate(manifest.queries):
            order = sorted(
                range(len(ids)),
                key=lambda column: (
                    -float(scores[row, column]),
                    method_keys[column].lower(),
                    ids[column],
                ),
            )
            ranked_keys = [method_keys[column] for column in order]
            relevant = set(manifest_query.relevant)
            rankings.append(ranked_keys)
            relevant_sets.append(relevant)
            first_rank = next(
                (position for position, key in enumerate(ranked_keys, start=1) if key in relevant),
                None,
            )
            per_query.append(
                {
                    "query": manifest_query.query,
                    "category": manifest_query.category,
                    "relevant": sorted(relevant),
                    "top": ranked_keys[:5],
                    "top_scores": [round(float(scores[row, column]), 4) for column in order[:5]],
                    "first_relevant_rank": first_rank,
                    "reciprocal_rank": round(reciprocal_rank(ranked_keys, relevant), 4),
                    "recall": {
                        str(k): round(recall_at_k(ranked_keys, relevant, k), 4) for k in k_values
                    },
                    "ndcg@5": round(ndcg_at_k(ranked_keys, relevant, 5), 4),
                }
            )
        metrics = compute_metrics(rankings, relevant_sets, k_values)
        results[method] = {
            "available": True,
            "label": labels[method],
            "error": None,
            "metrics": {key: round(value, 4) for key, value in metrics.items()},
            "per_query": per_query,
            "eligible_images": len(ids),
        }
    return results


def run_benchmark(
    index: ImageIndex,
    encoder: ImageEncoder,
    manifest: Manifest,
    *,
    alpha: float = 0.6,
    k_values: Sequence[int] = (1, 3, 5),
) -> dict[str, Any]:
    """Benchmark complet : recherche + qualité des légendes, sérialisable en JSON."""
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha doit être compris entre 0 et 1.")
    if index.embedding_model_id and index.embedding_model_id != encoder.model_id:
        raise ModelMismatchError(
            f"L'index a été encodé avec {index.embedding_model_id}, pas {encoder.model_id}."
        )
    methods = evaluate_retrieval(index, encoder, manifest, alpha=alpha, k_values=k_values)
    captions = evaluate_captions(index, manifest)
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "alpha": alpha,
        "clip_model": encoder.model_id,
        "k_values": list(k_values),
        "query_count": len(manifest.queries),
        "image_count": len(manifest.images),
        "methods": methods,
        "captions": captions,
    }
