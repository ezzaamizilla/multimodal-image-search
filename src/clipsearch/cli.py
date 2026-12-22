"""Interface en ligne de commande de clipsearch."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from clipsearch import __version__
from clipsearch.config import Settings
from clipsearch.config import settings as default_settings
from clipsearch.dataset import Manifest, ManifestError, import_manifest
from clipsearch.evaluation import run_benchmark
from clipsearch.index import (
    MODES,
    AddReport,
    ImageIndex,
    ModelMismatchError,
    SearchError,
    iter_image_files,
)
from clipsearch.models import BlipCaptioner, ClipEncoder, release_models


def _configure_stdio() -> None:
    """Force UTF-8 sur la sortie standard (console Windows en cp1252)."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        with contextlib.suppress(OSError, ValueError):
            reconfigure(encoding="utf-8", errors="replace")


def open_index(config: Settings) -> ImageIndex:
    """Ouvre (et recharge) l'index configuré."""
    config.ensure_dirs()
    return ImageIndex(config.index_dir, config.library_dir).load()


def _progress(label: str):
    def callback(done: int, total: int) -> None:
        print(f"{label} : {done}/{total}", flush=True)

    return callback


def _print_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> None:
    widths = [len(header) for header in headers]
    for row in rows:
        for index, cell in enumerate(row):
            widths[index] = max(widths[index], len(cell))
    print("  ".join(header.ljust(widths[i]) for i, header in enumerate(headers)))
    print("  ".join("-" * widths[i] for i in range(len(headers))))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _make_encoder(config: Settings) -> ClipEncoder:
    return ClipEncoder(config.clip_model, device=config.device, batch_size=config.batch_size)


def _make_captioner(config: Settings) -> BlipCaptioner:
    return BlipCaptioner(
        config.blip_model,
        device=config.device,
        batch_size=config.batch_size,
        max_new_tokens=config.blip_max_new_tokens,
        num_beams=config.blip_num_beams,
        no_repeat_ngram_size=config.blip_no_repeat_ngram,
    )


def _print_benchmark(report: dict) -> None:
    print(
        f"Benchmark — {report['image_count']} images, {report['query_count']} requêtes, "
        f"alpha = {report['alpha']}"
    )
    headers = ["Méthode", "Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5"]
    rows: list[list[str]] = []
    for method in ("clip", "blip", "hybrid"):
        block = report["methods"][method]
        if not block["available"]:
            rows.append([block["label"], "indisponible", "-", "-", "-", "-"])
            continue
        metrics = block["metrics"]
        rows.append(
            [
                block["label"],
                f"{metrics.get('recall@1', 0.0):.4f}",
                f"{metrics.get('recall@3', 0.0):.4f}",
                f"{metrics.get('recall@5', 0.0):.4f}",
                f"{metrics.get('mrr', 0.0):.4f}",
                f"{metrics.get('ndcg@5', 0.0):.4f}",
            ]
        )
    _print_table(headers, rows)
    captions = report["captions"]
    print(
        "\nQualité des légendes BLIP : "
        f"ROUGE-L F1 = {captions['rouge_l_f1']:.4f}, "
        f"token F1 = {captions['token_f1']:.4f} "
        f"({captions['images_evaluated']}/{report['image_count']} images)"
    )
    for method in ("clip", "blip", "hybrid"):
        block = report["methods"][method]
        if not block["available"]:
            print(f"  - {block['label']} indisponible : {block['error']}")


def cmd_index(args: argparse.Namespace, config: Settings) -> int:
    if not args.samples and not args.path:
        print("Indiquez --samples et/ou --path.", file=sys.stderr)
        return 2
    index = open_index(config)
    report = AddReport()
    if args.samples:
        manifest = Manifest.load(config.sample_manifest_path)
        report.merge(import_manifest(index, manifest))
    for raw in args.path or []:
        path = Path(raw).expanduser().resolve()
        if path.is_dir():
            files = iter_image_files(path)
        elif path.is_file():
            files = [path]
        else:
            print(f"Chemin introuvable : {path}", file=sys.stderr)
            continue
        report.merge(index.add_paths(files))
    print(
        f"Import : {report.added_count} ajoutée(s), {report.duplicate_count} doublon(s), "
        f"{len(report.errors)} erreur(s)."
    )
    for error in report.errors:
        print(f"  - {error}")
    pending = index.missing_embedding_ids()
    if not args.no_embed and pending:
        encoder = _make_encoder(config)
        try:
            count = index.embed_pending(encoder, _progress("Encodage CLIP"))
        finally:
            release_models(encoder)
        print(f"CLIP : {count} image(s) encodée(s) (dimension {index.stats().embedding_dim}).")
    stats = index.stats()
    print(
        f"Index : {stats.total} image(s), {stats.embedded} encodée(s) CLIP, "
        f"{stats.captioned} décrite(s) BLIP."
    )
    return 0


def cmd_status(args: argparse.Namespace, config: Settings) -> int:
    index = open_index(config)
    stats = index.stats()
    print(f"Dossier d'index   : {index.index_dir}")
    print(f"Bibliothèque      : {index.library_dir}")
    print(f"Modèle CLIP       : {index.embedding_model_id or '-'}")
    print(f"Images            : {stats.total}")
    print(f"Encodées CLIP     : {stats.embedded} (dimension {stats.embedding_dim or '-'})")
    print(f"Décrites BLIP     : {stats.captioned}")
    print(f"Légendes encodées : {stats.caption_embedded}")
    if args.verbose and index.records:
        rows = [
            [
                record.source_id or "-",
                record.filename,
                "oui" if record.id in index.embeddings else "non",
                record.caption or "-",
            ]
            for record in index.records_sorted()
        ]
        print()
        _print_table(["id", "fichier", "CLIP", "légende BLIP"], rows)
    return 0


def cmd_search(args: argparse.Namespace, config: Settings) -> int:
    index = open_index(config)
    encoder = _make_encoder(config)
    try:
        results = index.search(
            args.query, encoder, mode=args.mode, top_k=args.top_k, alpha=args.alpha
        )
    finally:
        release_models(encoder)
    if args.json:
        payload = [
            {
                "rank": result.rank,
                "id": result.record.source_id or result.record.id,
                "filename": result.record.filename,
                "score": round(result.score, 4),
                "clip_score": None if result.clip_score is None else round(result.clip_score, 4),
                "caption_score": None
                if result.caption_score is None
                else round(result.caption_score, 4),
                "caption": result.record.caption,
            }
            for result in results
        ]
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0
    print(f"Requête : {args.query} (mode {args.mode}, alpha={args.alpha}, top-{args.top_k})")
    for result in results:
        label = result.record.source_id or Path(result.record.filename).stem
        details = [f"score={result.score:.4f}"]
        if result.clip_score is not None:
            details.append(f"CLIP={result.clip_score:.4f}")
        if result.caption_score is not None:
            details.append(f"légende={result.caption_score:.4f}")
        print(f"{result.rank:>2}. {label:<12} {result.record.filename:<20} {'  '.join(details)}")
        if result.record.caption:
            print(f"      « {result.record.caption} »")
    return 0


def cmd_describe(args: argparse.Namespace, config: Settings) -> int:
    index = open_index(config)
    if args.all and index.records:
        for record in index.records.values():
            record.caption = None
            record.caption_model = None
            record.caption_generated_at = None
        index.caption_embeddings = {}
        index.save()
    if not index.missing_caption_ids():
        print("Toutes les images ont déjà une description BLIP (utilisez --all pour régénérer).")
        return 0
    captioner = _make_captioner(config)
    try:
        count = index.caption_missing(captioner, _progress("Génération BLIP"))
    finally:
        release_models(captioner)
    print(f"BLIP : {count} description(s) générée(s).")
    for record in index.records_sorted():
        if record.caption:
            print(f"- {record.source_id or record.filename} : « {record.caption} »")
    return 0


def cmd_evaluate(args: argparse.Namespace, config: Settings) -> int:
    manifest = Manifest.load(config.sample_manifest_path)
    index = open_index(config)
    encoder = _make_encoder(config)
    try:
        report = run_benchmark(index, encoder, manifest, alpha=args.alpha)
    finally:
        release_models(encoder)
    output = Path(args.output).expanduser().resolve() if args.output else config.benchmark_path
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    _print_benchmark(report)
    print(f"\nRapport enregistré : {output}")
    return 0


def cmd_demo(args: argparse.Namespace, config: Settings) -> int:
    manifest = Manifest.load(config.sample_manifest_path)
    index = open_index(config)
    if args.reset:
        removed = index.clear()
        print(f"Index vidé : {removed} image(s) supprimée(s).")
    report = import_manifest(index, manifest)
    print(
        f"Import démo : {report.added_count} ajoutée(s), {report.duplicate_count} doublon(s), "
        f"{len(report.errors)} erreur(s)."
    )
    for error in report.errors:
        print(f"  - {error}")

    print("\n[1/3] Encodage des images avec CLIP...")
    if index.missing_embedding_ids():
        encoder = _make_encoder(config)
        try:
            count = index.embed_pending(encoder, _progress("Encodage CLIP"))
        finally:
            release_models(encoder)
        print(f"{count} image(s) encodée(s).")
    else:
        print("Toutes les images sont déjà encodées.")

    print("\n[2/3] Génération des descriptions avec BLIP...")
    if index.missing_caption_ids():
        captioner = _make_captioner(config)
        try:
            count = index.caption_missing(captioner, _progress("Génération BLIP"))
        finally:
            release_models(captioner)
        print(f"{count} description(s) générée(s).")
    else:
        print("Toutes les images ont déjà une description.")
    for record in index.records_sorted():
        if record.caption:
            print(f"  - {record.source_id or record.filename} : « {record.caption} »")

    print("\n[3/3] Évaluation de la pertinence (CLIP, BLIP, hybride)...")
    encoder = _make_encoder(config)
    try:
        benchmark = run_benchmark(index, encoder, manifest, alpha=args.alpha)
    finally:
        release_models(encoder)
    config.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    config.benchmark_path.write_text(
        json.dumps(benchmark, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print()
    _print_benchmark(benchmark)
    print(f"\nRapport enregistré : {config.benchmark_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipsearch",
        description="Recherche d'images par texte avec CLIP et légendes BLIP.",
    )
    parser.add_argument("--version", action="version", version=f"clipsearch {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    p_index = subparsers.add_parser("index", help="Importer des images et les encoder avec CLIP")
    p_index.add_argument("--samples", action="store_true", help="Importer le jeu de démonstration")
    p_index.add_argument(
        "--path", action="append", help="Fichier ou dossier à importer (répétable)"
    )
    p_index.add_argument("--no-embed", action="store_true", help="Importer sans encoder avec CLIP")
    p_index.set_defaults(func=cmd_index)

    p_status = subparsers.add_parser("status", help="Afficher l'état de l'index")
    p_status.add_argument("--verbose", "-v", action="store_true")
    p_status.set_defaults(func=cmd_status)

    p_search = subparsers.add_parser(
        "search", help="Rechercher des images avec une requête textuelle"
    )
    p_search.add_argument("query", help="Phrase décrivant l'image recherchée (en anglais)")
    p_search.add_argument("--mode", choices=MODES, default="clip")
    p_search.add_argument("--top-k", type=int, default=5)
    p_search.add_argument("--alpha", type=float, default=0.6)
    p_search.add_argument("--json", action="store_true")
    p_search.set_defaults(func=cmd_search)

    p_describe = subparsers.add_parser("describe", help="Générer les descriptions BLIP manquantes")
    p_describe.add_argument("--all", action="store_true", help="Régénérer toutes les descriptions")
    p_describe.set_defaults(func=cmd_describe)

    p_evaluate = subparsers.add_parser(
        "evaluate", help="Évaluer CLIP, BLIP et l'hybride sur le manifeste"
    )
    p_evaluate.add_argument("--alpha", type=float, default=0.6)
    p_evaluate.add_argument("--output", help="Chemin du rapport JSON")
    p_evaluate.set_defaults(func=cmd_evaluate)

    p_demo = subparsers.add_parser("demo", help="Pipeline complet sur le jeu de démonstration")
    p_demo.add_argument("--alpha", type=float, default=0.6)
    p_demo.add_argument("--reset", action="store_true", help="Vider l'index avant de commencer")
    p_demo.set_defaults(func=cmd_demo)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args, default_settings))
    except (ManifestError, ModelMismatchError, SearchError, FileNotFoundError) as exc:
        print(f"Erreur : {exc}", file=sys.stderr)
        return 1
