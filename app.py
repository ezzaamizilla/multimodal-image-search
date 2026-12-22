"""Interface Streamlit — Multimodal Image Search (CLIP & BLIP).

Lancement local :
    streamlit run app.py
"""

from __future__ import annotations

import json
import threading
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image

from clipsearch.config import Settings
from clipsearch.dataset import Manifest, ManifestError, import_manifest
from clipsearch.evaluation import run_benchmark, subset_for_manifest
from clipsearch.index import (
    MODES,
    ImageIndex,
    ImageRecord,
    ModelMismatchError,
    SearchError,
    SearchResult,
    iter_image_files,
)
from clipsearch.models import BlipCaptioner, ClipEncoder, release_models

REPO_URL = "https://github.com/ezzaamizilla/multimodal-image-search"
CREDITS_URL = f"{REPO_URL}/blob/main/data/samples/CREDITS.md"
MODE_LABELS = {
    "clip": "CLIP direct",
    "blip": "Légendes BLIP",
    "hybrid": "Hybride (CLIP + BLIP)",
}
METRIC_COLUMNS = ("Recall@1", "Recall@3", "Recall@5", "MRR", "nDCG@5")
METRIC_KEYS = ("recall@1", "recall@3", "recall@5", "mrr", "ndcg@5")

CSS = """
<style>
:root { --ink: #0f172a; --muted: #64748b; --line: #e2e8f0; }
.stApp { background: linear-gradient(180deg, #f8fafc 0%, #eef2ff 55%, #f8fafc 100%); }
.block-container { padding-top: 1.3rem; padding-bottom: 3rem; max-width: 1320px; }
h1, h2, h3, h4, h5 { color: var(--ink); letter-spacing: -0.015em; }

.hero {
  background: linear-gradient(120deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
  color: #ffffff; border-radius: 20px; padding: 1.55rem 1.9rem 1.45rem;
  margin-bottom: 1rem; box-shadow: 0 14px 34px rgba(30, 58, 138, 0.22);
}
.hero .kick {
  text-transform: uppercase; letter-spacing: 0.16em; font-size: 0.72rem;
  font-weight: 700; color: #bfdbfe;
}
.hero h1 { color: #ffffff; font-size: 2.05rem; margin: 0.28rem 0 0.45rem; font-weight: 800; }
.hero p { color: #dbeafe; font-size: 0.98rem; margin: 0; max-width: 900px; line-height: 1.55; }
.hero .chips { margin-top: 0.9rem; display: flex; flex-wrap: wrap; gap: 0.4rem; }
.chip {
  background: rgba(255, 255, 255, 0.14); border: 1px solid rgba(255, 255, 255, 0.22);
  color: #eff6ff; padding: 0.18rem 0.62rem; border-radius: 999px;
  font-size: 0.75rem; font-weight: 600;
}

.badge {
  display: inline-block; padding: 0.12rem 0.55rem; border-radius: 999px;
  font-size: 0.72rem; font-weight: 700; line-height: 1.45; white-space: nowrap;
}
.badge-blue { background: #dbeafe; color: #1d4ed8; }
.badge-green { background: #dcfce7; color: #15803d; }
.badge-amber { background: #fef3c7; color: #b45309; }
.badge-slate { background: #e2e8f0; color: #334155; }

.check-card {
  background: #ffffff; border: 1px solid var(--line); border-radius: 14px;
  padding: 0.8rem 0.95rem; min-height: 112px;
  box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.check-card .t { font-weight: 700; color: var(--ink); font-size: 0.88rem; margin-bottom: 0.1rem; }
.check-card .d { color: var(--muted); font-size: 0.8rem; margin-bottom: 0.45rem; }

.formula {
  background: #0f172a; color: #e2e8f0; border-radius: 12px; padding: 0.85rem 1.05rem;
  font-family: "Cascadia Code", Consolas, monospace; font-size: 0.88rem; line-height: 1.7;
}

[data-testid="stSidebar"] { background: #ffffff; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] .block-container { padding-top: 1.2rem; }
div[data-testid="stVerticalBlockBorderWrapper"] { border-radius: 14px; }

.stTabs [data-baseweb="tab-list"] {
  gap: 0.25rem; background: #ffffff; padding: 0.35rem; border-radius: 14px;
  border: 1px solid var(--line); box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
}
.stTabs [data-baseweb="tab"] { border-radius: 10px; padding: 0.5rem 0.85rem; font-weight: 600; color: #475569; }
.stTabs [aria-selected="true"] { background: #eff6ff !important; color: #1d4ed8 !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
[data-testid="stAppDeployButton"] { display: none; }
</style>
"""


# --------------------------------------------------------------------------- ressources


@st.cache_resource
def get_config() -> Settings:
    """Configuration du projet (créée une fois par processus)."""
    config = Settings.from_env()
    config.ensure_dirs()
    return config


class ModelPool:
    """Charge au plus un modèle lourd à la fois (CLIP ou BLIP) pour limiter la RAM.

    Les machines sans GPU disposent souvent de peu de mémoire libre : avant de
    charger un modèle, l'autre est déchargé et le ramasse-miettes est forcé.
    """

    def __init__(self, config: Settings) -> None:
        self.config = config
        self._lock = threading.Lock()
        self._encoder: ClipEncoder | None = None
        self._captioner: BlipCaptioner | None = None

    def encoder(self) -> ClipEncoder:
        with self._lock:
            if self._encoder is None:
                release_models(self._captioner)
                self._captioner = None
                self._encoder = ClipEncoder(
                    self.config.clip_model,
                    device=self.config.device,
                    batch_size=self.config.batch_size,
                ).load()
            return self._encoder

    def captioner(self) -> BlipCaptioner:
        with self._lock:
            if self._captioner is None:
                release_models(self._encoder)
                self._encoder = None
                self._captioner = BlipCaptioner(
                    self.config.blip_model,
                    device=self.config.device,
                    batch_size=self.config.batch_size,
                    max_new_tokens=self.config.blip_max_new_tokens,
                    num_beams=self.config.blip_num_beams,
                    no_repeat_ngram_size=self.config.blip_no_repeat_ngram,
                ).load()
            return self._captioner

    def unload(self) -> None:
        with self._lock:
            release_models(self._encoder, self._captioner)
            self._encoder = None
            self._captioner = None

    @property
    def loaded(self) -> str | None:
        if self._encoder is not None:
            return f"CLIP — {self._encoder.model_id}"
        if self._captioner is not None:
            return f"BLIP — {self._captioner.model_id}"
        return None


@st.cache_resource
def get_pool() -> ModelPool:
    return ModelPool(get_config())


def load_index(config: Settings) -> ImageIndex:
    config.ensure_dirs()
    return ImageIndex(config.index_dir, config.library_dir).load()


def load_manifest(config: Settings) -> Manifest | None:
    try:
        return Manifest.load(config.sample_manifest_path)
    except ManifestError:
        return None


def sample_records_for(index: ImageIndex, manifest: Manifest) -> list[ImageRecord]:
    by_source = {record.source_id: record for record in index.records.values() if record.source_id}
    return [by_source[image.id] for image in manifest.images if image.id in by_source]


def load_thumbnail(record: ImageRecord, index: ImageIndex) -> Image.Image | None:
    path = index.record_path(record)
    if not path.exists():
        return None
    try:
        with Image.open(path) as image:
            return image.convert("RGB").copy()
    except OSError:
        return None


def load_saved_benchmark(config: Settings) -> dict[str, Any] | None:
    path = config.benchmark_path
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) and "methods" in payload else None


def save_benchmark(config: Settings, report: dict[str, Any]) -> None:
    config.benchmark_path.parent.mkdir(parents=True, exist_ok=True)
    config.benchmark_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def flash(message: str, icon: str = "✅") -> None:
    """Affiche un toast au prochain rendu (après un st.rerun)."""
    st.session_state["_flash"] = (message, icon)


def invalidate_search() -> None:
    st.session_state.pop("search_payload", None)


# --------------------------------------------------------------------------- actions


def embed_with_progress(
    container: Any,
    index: ImageIndex,
    encoder: ClipEncoder,
    *,
    record_ids: Collection[str] | None = None,
) -> int:
    bar = container.progress(0.0, text="Encodage CLIP…")

    def callback(done: int, total: int) -> None:
        bar.progress(
            min(1.0, done / max(1, total)), text=f"Encodage CLIP — {done}/{total} image(s)"
        )

    try:
        return index.embed_pending(encoder, callback, record_ids=record_ids)
    finally:
        bar.empty()


def caption_with_progress(
    container: Any,
    index: ImageIndex,
    captioner: BlipCaptioner,
    *,
    record_ids: Collection[str] | None = None,
) -> int:
    bar = container.progress(0.0, text="Génération BLIP…")

    def callback(done: int, total: int) -> None:
        bar.progress(
            min(1.0, done / max(1, total)), text=f"Génération BLIP — {done}/{total} image(s)"
        )

    try:
        return index.caption_missing(captioner, callback, record_ids=record_ids)
    finally:
        bar.empty()


def action_embed(
    container: Any,
    index: ImageIndex,
    pool: ModelPool,
    *,
    record_ids: Collection[str] | None = None,
) -> int:
    notice = container.empty()
    notice.info("Chargement de CLIP (téléchargement au premier usage, ~600 Mo)…")
    try:
        encoder = pool.encoder()
    finally:
        notice.empty()
    return embed_with_progress(container, index, encoder, record_ids=record_ids)


def action_caption(
    container: Any,
    index: ImageIndex,
    pool: ModelPool,
    *,
    record_ids: Collection[str] | None = None,
) -> int:
    notice = container.empty()
    notice.info("Chargement de BLIP (téléchargement au premier usage, ~1 Go)…")
    try:
        captioner = pool.captioner()
    finally:
        notice.empty()
    return caption_with_progress(container, index, captioner, record_ids=record_ids)


# --------------------------------------------------------------------------- rendu


def render_sidebar(config: Settings, pool: ModelPool, index: ImageIndex) -> None:
    with st.sidebar:
        st.markdown("### 🔎 Multimodal Image Search")
        st.caption("CLIP · BLIP · PyTorch · Streamlit")
        stats = index.stats()
        col_images, col_clip, col_blip = st.columns(3)
        col_images.metric("Images", stats.total)
        col_clip.metric("CLIP", stats.embedded)
        col_blip.metric("BLIP", stats.captioned)
        st.progress(
            stats.embedded / stats.total if stats.total else 0.0,
            text=f"Encodage CLIP : {stats.embedded}/{stats.total}",
        )
        st.progress(
            stats.captioned / stats.total if stats.total else 0.0,
            text=f"Légendes BLIP : {stats.captioned}/{stats.total}",
        )
        st.divider()
        st.markdown("**Modèles**")
        st.caption(f"CLIP : `{index.embedding_model_id or config.clip_model}`")
        st.caption(f"BLIP : `{config.blip_model}`")
        st.caption(f"Périphérique : `{config.device}` · lots de {config.batch_size}")
        loaded = pool.loaded
        if loaded:
            st.success(f"🧠 En mémoire : {loaded}")
            if st.button("Décharger les modèles", key="btn_unload", width="stretch"):
                pool.unload()
                flash("Modèles déchargés de la mémoire.", "🧠")
                st.rerun()
        else:
            st.caption("Aucun modèle en mémoire. Un seul modèle lourd est gardé à la fois.")
        st.divider()
        st.markdown("**Jeu de démonstration**")
        st.caption("12 photos libres (Wikimedia Commons, Openverse) et 18 requêtes annotées.")
        st.markdown(f"[Crédits et licences]({CREDITS_URL}) · [Code source]({REPO_URL})")
        st.caption("Licence MIT · traitement 100 % local")


def render_hero() -> None:
    st.markdown(
        """
        <div class="hero">
          <div class="kick">Projet académique · Recherche multimodale d'images</div>
          <h1>Multimodal Image Search – CLIP &amp; BLIP</h1>
          <p>Importez un ensemble d'images, encodez-les avec CLIP, recherchez-les avec une
          phrase, générez des légendes avec BLIP, puis comparez les approches et mesurez
          leur pertinence.</p>
          <div class="chips">
            <span class="chip">CLIP ViT-B/32</span>
            <span class="chip">BLIP base</span>
            <span class="chip">PyTorch CPU</span>
            <span class="chip">Hugging Face</span>
            <span class="chip">Streamlit</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def record_badges(index: ImageIndex, record: ImageRecord) -> str:
    if record.id in index.embeddings:
        clip_badge = "<span class='badge badge-green'>CLIP ✓</span>"
    else:
        clip_badge = "<span class='badge badge-amber'>CLIP en attente</span>"
    if record.caption:
        blip_badge = "<span class='badge badge-blue'>BLIP ✓</span>"
    else:
        blip_badge = "<span class='badge badge-slate'>BLIP —</span>"
    return f"{clip_badge} {blip_badge}"


# --------------------------------------------------------------------------- onglet 1


def render_import_tab(
    config: Settings,
    pool: ModelPool,
    index: ImageIndex,
    manifest: Manifest | None,
) -> None:
    st.subheader("1 · Importer un ensemble d'images")
    st.caption(
        "Les images sont copiées dans la bibliothèque locale (`artifacts/library`) et "
        "l'index est sauvegardé sur disque : il est rechargé à chaque ouverture."
    )
    col_sample, col_upload = st.columns([1, 1.25], gap="medium")
    with col_sample, st.container(border=True):
        st.markdown("##### 🎁 Jeu de démonstration")
        if manifest is None:
            st.warning("Manifeste introuvable (`data/samples/manifest.json`).")
        else:
            imported = len(sample_records_for(index, manifest))
            st.markdown(
                f"**{len(manifest.images)} photos libres** et "
                f"**{len(manifest.queries)} requêtes annotées** pour tester la recherche "
                "et lancer le benchmark."
            )
            st.caption(
                f"Déjà importées : {imported}/{len(manifest.images)} · sources : "
                "Wikimedia Commons, Openverse (`data/samples/CREDITS.md`)."
            )
            if st.button(
                "Importer le jeu de démonstration", key="btn_import_samples", width="stretch"
            ):
                report = import_manifest(index, manifest)
                invalidate_search()
                flash(
                    f"Jeu de démonstration : {report.added_count} ajoutée(s), "
                    f"{report.duplicate_count} doublon(s).",
                    "🎁",
                )
                st.rerun()
    with col_upload, st.container(border=True):
        st.markdown("##### 🖼️ Mes images")
        uploaded = st.file_uploader(
            "Fichiers JPG, PNG, WebP, BMP ou GIF",
            type=["jpg", "jpeg", "png", "webp", "bmp", "gif"],
            accept_multiple_files=True,
            key="uploader",
        )
        if st.button(
            "Ajouter les fichiers",
            key="btn_add_uploads",
            type="primary",
            width="stretch",
            disabled=not uploaded,
        ):
            report = index.add_uploads([(file.name, file.getvalue()) for file in uploaded or []])
            invalidate_search()
            if report.errors:
                st.session_state["_upload_errors"] = report.errors
            flash(
                f"{report.added_count} image(s) ajoutée(s), {report.duplicate_count} doublon(s).",
                "🖼️",
            )
            st.rerun()
        upload_errors = st.session_state.pop("_upload_errors", None)
        if upload_errors:
            st.error("Fichiers ignorés :\n\n" + "\n".join(f"- {error}" for error in upload_errors))
        st.caption("Les doublons (contenu identique) sont ignorés automatiquement.")

    with st.expander("📁 Importer un dossier local"):
        folder = st.text_input(
            "Chemin du dossier",
            placeholder="C:\\Users\\...\\Pictures",
            key="folder_path",
        )
        recursive = st.checkbox("Inclure les sous-dossiers", value=True, key="folder_recursive")
        if st.button("Importer le dossier", key="btn_import_folder", disabled=not folder.strip()):
            try:
                files = iter_image_files(Path(folder.strip()).expanduser(), recursive=recursive)
            except (FileNotFoundError, NotADirectoryError, OSError) as exc:
                st.error(str(exc))
            else:
                report = index.add_paths(files)
                invalidate_search()
                flash(
                    f"Dossier : {report.added_count} ajoutée(s), "
                    f"{report.duplicate_count} doublon(s), {len(report.errors)} erreur(s).",
                    "📁",
                )
                st.rerun()

    stats = index.stats()
    with st.container(border=True):
        left, right = st.columns([2.4, 1], vertical_alignment="center")
        with left:
            st.markdown("##### ⚡ Encodage CLIP")
            if stats.total == 0:
                st.caption("Importez d'abord des images.")
            elif stats.pending_embeddings == 0:
                st.success(
                    f"Les {stats.embedded} images sont encodées avec CLIP "
                    f"({stats.embedding_dim} dimensions)."
                )
            else:
                st.markdown(
                    f"**{stats.pending_embeddings}** image(s) attendent leur embedding CLIP. "
                    f"Le modèle `{config.clip_model}` est téléchargé au premier usage (~600 Mo)."
                )
        with right:
            start_embed = stats.pending_embeddings > 0 and st.button(
                f"Encoder avec CLIP ({stats.pending_embeddings})",
                key="btn_embed",
                type="primary",
                width="stretch",
            )
        feedback = st.container()
        if start_embed:
            try:
                count = action_embed(feedback, index, pool)
            except Exception as exc:  # noqa: BLE001 - message lisible pour l'utilisateur
                st.error(f"Échec de l'encodage CLIP : {exc}")
            else:
                invalidate_search()
                flash(f"{count} image(s) encodée(s) avec CLIP.", "⚡")
                st.rerun()

    records = index.records_sorted()
    st.markdown(f"#### Bibliothèque ({len(records)} image(s))")
    if not records:
        st.info("La bibliothèque est vide. Importez le jeu de démonstration ou vos propres images.")
        return
    gallery_columns = st.columns(4, gap="medium")
    for position, record in enumerate(records):
        with gallery_columns[position % 4], st.container(border=True):
            image = load_thumbnail(record, index)
            if image is not None:
                st.image(image, width="stretch")
            else:
                st.warning("Image manquante dans la bibliothèque.")
            st.markdown(f"**{record.source_id or record.filename}**")
            st.caption(f"{record.filename} · {record.width}×{record.height}")
            st.markdown(record_badges(index, record), unsafe_allow_html=True)
            if record.caption:
                st.caption(f"🗒️ {record.caption}")

    with st.expander("🧹 Gérer la bibliothèque"):
        labels = {
            record.id: f"{record.source_id or record.filename} ({record.filename})"
            for record in records
        }
        selected = st.selectbox(
            "Image à supprimer",
            options=list(labels),
            format_func=labels.get,
            key="remove_select",
        )
        if st.button("Supprimer cette image", key="btn_remove"):
            index.remove(selected)
            invalidate_search()
            flash("Image supprimée de la bibliothèque.", "🧹")
            st.rerun()
        confirm = st.checkbox("Je confirme vouloir vider entièrement l'index", key="confirm_clear")
        if st.button("Vider l'index", key="btn_clear", disabled=not confirm):
            removed = index.clear()
            invalidate_search()
            flash(f"Index vidé ({removed} image(s) supprimée(s)).", "🧹")
            st.rerun()


# --------------------------------------------------------------------------- onglet 2


def result_name(result: SearchResult) -> str:
    record = result.record
    return record.source_id or Path(record.filename).stem


def format_score(value: float | None) -> str:
    return "—" if value is None else f"{value:.3f}"


def render_result_row(result: SearchResult, index: ImageIndex) -> None:
    record = result.record
    with st.container(border=True):
        image_col, text_col = st.columns([1.05, 2.6], gap="medium")
        with image_col:
            image = load_thumbnail(record, index)
            if image is not None:
                st.image(image, width="stretch")
            else:
                st.warning("Image introuvable dans la bibliothèque.")
        with text_col:
            st.markdown(f"#### #{result.rank} · {result_name(result)}")
            details = f"`{record.filename}` · {record.width}×{record.height} px"
            if record.title:
                details += f" · {record.title}"
            st.caption(details)
            score_col, clip_col, caption_col = st.columns(3)
            score_col.metric("Score", f"{result.score:.3f}")
            clip_col.metric("Similarité CLIP", format_score(result.clip_score))
            caption_col.metric("Similarité légende", format_score(result.caption_score))
            if record.caption:
                st.markdown(f"🗒️ **Légende BLIP :** {record.caption}")
            else:
                st.caption("Aucune légende BLIP pour cette image.")


def render_result_card(result: SearchResult, index: ImageIndex) -> None:
    record = result.record
    with st.container(border=True):
        image = load_thumbnail(record, index)
        if image is not None:
            st.image(image, width="stretch")
        st.markdown(f"**#{result.rank} · {result_name(result)}**")
        st.caption(f"score {result.score:.3f} · `{record.filename}`")
        if record.caption:
            st.caption(f"🗒️ {record.caption}")


def render_search_payload(payload: dict[str, Any], index: ImageIndex) -> None:
    query = payload["query"]
    results: dict[str, list[SearchResult]] = payload["results"]
    errors: dict[str, str] = payload["errors"]
    alpha: float = payload["alpha"]
    st.markdown(f"#### Résultats pour « {query} »")
    if payload["compare"]:
        st.caption(
            "Même requête, même bibliothèque : chaque colonne classe les images avec une "
            "approche différente."
        )
        columns = st.columns(3, gap="medium")
        for column, mode in zip(columns, MODES, strict=True):
            with column:
                label = MODE_LABELS[mode] + (f" · α = {alpha:.2f}" if mode == "hybrid" else "")
                st.markdown(f"##### {label}")
                if mode in errors:
                    st.warning(errors[mode])
                    continue
                for result in results.get(mode, []):
                    render_result_card(result, index)
        rows = []
        for mode in MODES:
            if mode not in results or not results[mode]:
                continue
            top = results[mode][0]
            rows.append(
                {
                    "Mode": MODE_LABELS[mode],
                    "Top-1": result_name(top),
                    "Score top-1": round(top.score, 4),
                    "Top-3": " → ".join(result_name(item) for item in results[mode][:3]),
                }
            )
        if rows:
            st.markdown("##### Synthèse du classement")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        for mode, mode_results in results.items():
            suffix = f" · α = {alpha:.2f}" if mode == "hybrid" else ""
            st.caption(f"Mode : **{MODE_LABELS[mode]}**{suffix}")
            for result in mode_results:
                render_result_row(result, index)
        for message in errors.values():
            st.warning(message)


def render_search_tab(config: Settings, pool: ModelPool, index: ImageIndex) -> None:
    st.subheader("2 · Rechercher une image avec une phrase")
    st.caption(
        "💡 CLIP et BLIP sont entraînés en anglais : écrivez la requête en anglais "
        "(« a red double-decker bus ») pour de meilleurs résultats."
    )
    stats = index.stats()
    if stats.embedded == 0:
        st.info("Aucune image encodée avec CLIP. Commencez par l'onglet « Importer & indexer ».")
        return
    with st.form("search_form", border=True):
        query = st.text_input(
            "Requête textuelle",
            placeholder="ex. a white cat looking at the camera",
            key="search_query_input",
        )
        col_k, col_mode, col_alpha, col_compare = st.columns([1, 1.3, 1.5, 1.6])
        with col_k:
            top_k = st.slider("Résultats", 1, 10, 5, key="search_top_k")
        with col_mode:
            mode = st.selectbox(
                "Mode", options=list(MODES), format_func=MODE_LABELS.get, key="search_mode"
            )
        with col_alpha:
            alpha = st.slider(
                "α de la fusion hybride",
                0.0,
                1.0,
                0.6,
                0.05,
                key="search_alpha",
                help="score = α × similarité CLIP (image–texte) + (1 − α) × similarité légende BLIP",
            )
        with col_compare:
            compare = st.checkbox(
                "Comparer les 3 modes côte à côte", value=True, key="search_compare"
            )
        submitted = st.form_submit_button("Rechercher", type="primary")
    if submitted:
        text = query.strip()
        if not text:
            st.warning("Saisissez une requête textuelle.")
        else:
            results: dict[str, list[SearchResult]] = {}
            errors: dict[str, str] = {}
            modes_to_run = list(MODES) if compare else [mode]
            try:
                with st.spinner("Recherche en cours…"):
                    for current_mode in modes_to_run:
                        try:
                            results[current_mode] = index.search(
                                text,
                                pool.encoder(),
                                mode=current_mode,
                                top_k=top_k,
                                alpha=alpha,
                            )
                        except (SearchError, ModelMismatchError) as exc:
                            errors[current_mode] = str(exc)
            except Exception as exc:  # noqa: BLE001 - message lisible pour l'utilisateur
                st.error(f"Échec de la recherche : {exc}")
            else:
                st.session_state["search_payload"] = {
                    "query": text,
                    "top_k": top_k,
                    "alpha": alpha,
                    "compare": compare,
                    "results": results,
                    "errors": errors,
                }
    if stats.captioned == 0:
        st.caption(
            "Astuce : générez des légendes BLIP dans l'onglet « Décrire (BLIP) » pour "
            "activer le mode Légendes BLIP (la fusion hybride se rabat sur CLIP sans légende)."
        )
    payload = st.session_state.get("search_payload")
    if payload:
        render_search_payload(payload, index)


# --------------------------------------------------------------------------- onglet 3


def render_caption_tab(config: Settings, pool: ModelPool, index: ImageIndex) -> None:
    st.subheader("3 · Générer des descriptions avec BLIP")
    st.caption(
        "BLIP produit une légende en anglais pour chaque image. Ces légendes alimentent "
        "le mode « Légendes BLIP » et la fusion hybride."
    )
    stats = index.stats()
    if stats.total == 0:
        st.info("Importez d'abord des images dans l'onglet « Importer & indexer ».")
        return
    with st.container(border=True):
        left, right = st.columns([2.4, 1], vertical_alignment="center")
        with left:
            st.markdown(
                f"**{stats.captioned}/{stats.total}** image(s) décrite(s) · "
                f"**{stats.caption_embedded}** légende(s) encodée(s) dans l'espace CLIP."
            )
            if stats.pending_captions:
                st.caption(
                    f"Modèle `{config.blip_model}` · génération CPU (quelques secondes par "
                    f"image) · téléchargement ~1 Go au premier usage."
                )
            else:
                st.success("Toutes les images ont une description BLIP.")
        with right:
            start_caption = stats.pending_captions > 0 and st.button(
                f"Décrire {stats.pending_captions} image(s)",
                key="btn_caption",
                type="primary",
                width="stretch",
            )
        feedback = st.container()
        if start_caption:
            try:
                count = action_caption(feedback, index, pool)
            except Exception as exc:  # noqa: BLE001 - message lisible pour l'utilisateur
                st.error(f"Échec de la génération BLIP : {exc}")
            else:
                invalidate_search()
                flash(f"{count} description(s) générée(s) avec BLIP.", "📝")
                st.rerun()

    captioned = [record for record in index.records_sorted() if record.caption]
    if not captioned:
        st.info("Aucune description pour le moment. Cliquez sur « Décrire » pour lancer BLIP.")
        return
    st.markdown(f"#### Images décrites ({len(captioned)})")
    columns = st.columns(3, gap="medium")
    for position, record in enumerate(captioned):
        with columns[position % 3], st.container(border=True):
            image = load_thumbnail(record, index)
            if image is not None:
                st.image(image, width="stretch")
            st.markdown(f"**{record.source_id or record.filename}**")
            st.markdown(f"🗒️ {record.caption}")
            st.caption(f"`{record.caption_model or 'BLIP'}` · {record.filename}")


# --------------------------------------------------------------------------- onglet 4


def run_full_benchmark(
    config: Settings,
    pool: ModelPool,
    index: ImageIndex,
    manifest: Manifest,
    alpha: float,
) -> dict[str, Any] | None:
    status = st.status("Benchmark en cours…", expanded=True)
    try:
        with status:
            container = st.container()
            st.write("1. Import des images du manifeste (doublons ignorés)…")
            import_manifest(index, manifest)
            records = sample_records_for(index, manifest)
            ids = [record.id for record in records]
            pending_embed = [rid for rid in ids if rid not in index.embeddings]
            if pending_embed:
                st.write(f"2. Encodage CLIP de {len(pending_embed)} image(s)…")
                action_embed(container, index, pool, record_ids=pending_embed)
            else:
                st.write("2. Embeddings CLIP déjà présents.")
            pending_captions = [rid for rid in ids if not index.records[rid].caption]
            if pending_captions:
                st.write(
                    f"3. Génération BLIP de {len(pending_captions)} légende(s) "
                    "(CPU, quelques minutes)…"
                )
                action_caption(container, index, pool, record_ids=pending_captions)
            else:
                st.write("3. Légendes BLIP déjà présentes.")
            st.write("4. Encodage des légendes dans l'espace CLIP…")
            encoder = pool.encoder()
            index.ensure_caption_embeddings(encoder, record_ids=ids)
            st.write("5. Calcul des métriques (CLIP, BLIP, hybride)…")
            view = subset_for_manifest(index, manifest)
            report = run_benchmark(view, encoder, manifest, alpha=alpha)
            save_benchmark(config, report)
            st.session_state["benchmark_report"] = report
            invalidate_search()
        status.update(label="Benchmark terminé", state="complete", expanded=False)
        return report
    except Exception as exc:  # noqa: BLE001 - message lisible pour l'utilisateur
        status.update(label="Échec du benchmark", state="error", expanded=True)
        st.error(f"Erreur pendant le benchmark : {exc}")
        return None


def render_benchmark(report: dict[str, Any]) -> None:
    methods = report["methods"]
    st.markdown("#### Résultats du benchmark")
    st.caption(
        f"{report['image_count']} images · {report['query_count']} requêtes · "
        f"α = {report['alpha']:.2f} · CLIP : `{report['clip_model']}` · "
        f"généré le {report['generated_at'][:10]}"
    )
    rows = []
    for key in MODES:
        block = methods[key]
        if not block["available"]:
            rows.append({"Méthode": block["label"], **{column: None for column in METRIC_COLUMNS}})
            continue
        metrics = block["metrics"]
        rows.append(
            {
                "Méthode": block["label"],
                **{
                    column: metrics.get(metric)
                    for column, metric in zip(METRIC_COLUMNS, METRIC_KEYS, strict=True)
                },
            }
        )
    frame = pd.DataFrame(rows)
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        column_config={
            column: st.column_config.NumberColumn(column, format="%.3f")
            for column in METRIC_COLUMNS
        },
    )
    for key in MODES:
        block = methods[key]
        if not block["available"]:
            st.warning(f"{block['label']} indisponible : {block['error']}")

    chart_rows = []
    for key in MODES:
        block = methods[key]
        if not block["available"]:
            continue
        for column, metric in zip(METRIC_COLUMNS, METRIC_KEYS, strict=True):
            chart_rows.append(
                {
                    "Métrique": column,
                    "Méthode": block["label"],
                    "Score": float(block["metrics"].get(metric, 0.0)),
                }
            )
    if chart_rows:
        chart = (
            pd.DataFrame(chart_rows)
            .pivot(index="Métrique", columns="Méthode", values="Score")
            .reindex(list(METRIC_COLUMNS))
        )
        st.bar_chart(
            chart,
            stack=False,
            sort=False,
            y_label="Score",
            x_label="Métrique",
            height=360,
        )

    captions = report["captions"]
    st.markdown("#### Qualité des descriptions BLIP")
    caption_col, token_col, count_col = st.columns(3)
    caption_col.metric("ROUGE-L F1", f"{captions['rouge_l_f1']:.3f}")
    token_col.metric("Token F1", f"{captions['token_f1']:.3f}")
    count_col.metric("Images évaluées", f"{captions['images_evaluated']}/{report['image_count']}")
    st.caption(
        "Chaque légende BLIP est comparée à la meilleure des descriptions de référence "
        "du manifeste (chevauchement lexical, mots vides anglais retirés)."
    )

    with st.expander("🔎 Détail par requête"):
        available = [key for key in MODES if methods[key]["available"]]
        selected = st.selectbox(
            "Méthode",
            options=available,
            format_func=lambda key: methods[key]["label"],
            key="detail_method",
        )
        detail_rows = []
        for item in methods[selected]["per_query"]:
            detail_rows.append(
                {
                    "Requête": item["query"],
                    "Catégorie": item["category"] or "—",
                    "Top-1": item["top"][0] if item["top"] else "—",
                    "1er pertinent": item["first_relevant_rank"] or "—",
                    "RR": item["reciprocal_rank"],
                    "Recall@1": item["recall"].get("1"),
                    "nDCG@5": item["ndcg@5"],
                    "Top-3": " → ".join(item["top"][:3]),
                }
            )
        st.dataframe(pd.DataFrame(detail_rows), hide_index=True, width="stretch")

    with st.expander("🗒️ Légendes BLIP et descriptions de référence"):
        caption_rows = [
            {
                "Image": item["id"],
                "Légende BLIP": item["caption"],
                "Référence": item["reference"],
                "ROUGE-L F1": item["rouge_l_f1"],
                "Token F1": item["token_f1"],
            }
            for item in captions["per_image"]
        ]
        if caption_rows:
            st.dataframe(pd.DataFrame(caption_rows), hide_index=True, width="stretch")
        else:
            st.info("Aucune légende BLIP à comparer.")

    st.download_button(
        "Télécharger le rapport JSON",
        data=json.dumps(report, ensure_ascii=False, indent=2),
        file_name="benchmark.json",
        mime="application/json",
        key="btn_download_benchmark",
    )


def render_eval_tab(
    config: Settings,
    pool: ModelPool,
    index: ImageIndex,
    manifest: Manifest | None,
) -> None:
    st.subheader("4 · Mesurer la pertinence et comparer les approches")
    if manifest is None:
        st.error(
            "Manifeste de démonstration introuvable (`data/samples/manifest.json`). "
            "Le benchmark nécessite ce fichier."
        )
        return
    st.caption(
        "Le benchmark compare CLIP direct, les légendes BLIP et la fusion hybride sur "
        f"les {len(manifest.images)} photos et {len(manifest.queries)} requêtes annotées "
        "du jeu de démonstration."
    )
    records = sample_records_for(index, manifest)
    ids = [record.id for record in records]
    missing_import = len(manifest.images) - len(records)
    pending_embed = [rid for rid in ids if rid not in index.embeddings]
    pending_captions = [rid for rid in ids if not index.records[rid].caption]
    pending_vectors = [
        rid for rid in ids if index.records[rid].caption and rid not in index.caption_embeddings
    ]
    total = len(manifest.images)
    checks = [
        ("Images importées", missing_import == 0, f"{len(records)}/{total}"),
        ("Encodage CLIP", not pending_embed, f"{len(ids) - len(pending_embed)}/{total}"),
        (
            "Légendes BLIP",
            not pending_captions,
            f"{len(ids) - len(pending_captions)}/{total}",
        ),
        (
            "Légendes encodées",
            not pending_vectors,
            f"{len(ids) - len(pending_vectors)}/{total}",
        ),
    ]
    columns = st.columns(len(checks))
    for column, (label, ready, detail) in zip(columns, checks, strict=True):
        with column:
            badge = "badge-green'>✓ prêt" if ready else "badge-amber'>à faire"
            st.markdown(
                f"<div class='check-card'><div class='t'>{label}</div>"
                f"<div class='d'>{detail}</div><span class='badge {badge}</span></div>",
                unsafe_allow_html=True,
            )

    st.write("")
    control_alpha, control_run, control_only = st.columns(
        [1.2, 1.5, 1.0], vertical_alignment="bottom"
    )
    with control_alpha:
        alpha = st.slider("α de la fusion hybride", 0.0, 1.0, 0.6, 0.05, key="eval_alpha")
    with control_run:
        run_full = st.button(
            "Lancer le benchmark complet",
            type="primary",
            width="stretch",
            key="btn_eval_run",
            help=(
                "Importe le jeu de démonstration si besoin, encode les images avec CLIP, "
                "génère les légendes BLIP manquantes, puis calcule toutes les métriques."
            ),
        )
    with control_only:
        run_eval = st.button(
            "Évaluer seulement",
            width="stretch",
            key="btn_eval_only",
            help="Recalcule les métriques à partir des embeddings et légendes déjà présents.",
        )
    fresh: dict[str, Any] | None = None
    if run_full:
        fresh = run_full_benchmark(config, pool, index, manifest, alpha)
    elif run_eval:
        if pending_embed or pending_captions:
            st.warning(
                "Prérequis manquants : lancez le benchmark complet pour encoder les images "
                "et générer les légendes BLIP."
            )
        else:
            try:
                with st.spinner("Évaluation en cours…"):
                    encoder = pool.encoder()
                    index.ensure_caption_embeddings(encoder, record_ids=ids)
                    view = subset_for_manifest(index, manifest)
                    fresh = run_benchmark(view, encoder, manifest, alpha=alpha)
                save_benchmark(config, fresh)
                st.session_state["benchmark_report"] = fresh
                flash("Évaluation terminée.", "📊")
            except Exception as exc:  # noqa: BLE001 - message lisible pour l'utilisateur
                st.error(f"Échec de l'évaluation : {exc}")

    report = fresh or st.session_state.get("benchmark_report") or load_saved_benchmark(config)
    if report is None:
        st.info(
            "Aucun rapport pour le moment. Cliquez sur « Lancer le benchmark complet » : "
            "l'application importe le jeu de démonstration, encode les images avec CLIP, "
            "génère les légendes avec BLIP puis calcule les métriques."
        )
        return
    render_benchmark(report)


# --------------------------------------------------------------------------- onglet 5


def render_method_tab() -> None:
    st.subheader("5 · Méthode, métriques et limites")
    st.markdown(
        """
##### Pipeline

1. **Import** : chaque image est validée avec Pillow, hachée (SHA-256) pour détecter les
   doublons, copiée dans `artifacts/library/` et décrite dans `artifacts/index/metadata.json`.
2. **Encodage CLIP** : l'encodeur d'images CLIP produit un vecteur de 512 dimensions,
   normalisé en norme L2, stocké dans `artifacts/index/embeddings.npz`.
3. **Recherche** : la requête est encodée par l'encodeur de textes CLIP dans le même espace ;
   la similarité cosinus classe les images.
4. **Légendes BLIP** : BLIP génère une phrase anglaise par image. Pour la recherche, chaque
   légende est encodée par l'encodeur de textes CLIP (similarité texte–texte).
5. **Évaluation** : les classements des trois approches sont comparés aux images pertinentes
   annotées, et les légendes sont comparées aux descriptions de référence.
        """
    )
    st.markdown("##### Formules")
    st.markdown(
        """
<div class="formula">
s_CLIP(q, i)    = cos(f_texte(q), f_image(i)) = f_texte(q) · f_image(i)<br>
s_BLIP(q, i)    = cos(g_texte(q), g_texte(c_i))   avec c_i = BLIP(i)<br>
s_hybride(q, i) = α · s_CLIP(q, i) + (1 − α) · s_BLIP(q, i)   (α = 0,6 par défaut)
</div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "Les vecteurs CLIP étant normalisés L2, le cosinus se réduit au produit scalaire. "
        "Sans légende BLIP pour une image, s_BLIP prend la similarité CLIP de l'image "
        "(la fusion se rabat alors sur CLIP)."
    )
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
##### Métriques de classement

- **Recall@K** : part des images pertinentes présentes dans les K premiers résultats,
  moyennée sur les requêtes.
- **MRR** (Mean Reciprocal Rank) : moyenne de l'inverse du rang du premier résultat
  pertinent (0 si absent).
- **nDCG@5** : qualité du classement binaire (pertinent / non pertinent) pondérée par
  `1 / log2(rang + 1)`, normalisée par l'idéal.

##### Qualité des légendes BLIP

- **ROUGE-L F1** : F1 de la plus longue sous-séquence commune de mots significatifs.
- **Token F1** : F1 sur le chevauchement des mots (multi-ensembles).
- Mots vides anglais retirés ; comparaison à la meilleure description de référence.
            """
        )
    with right:
        st.markdown(
            """
##### Jeu de démonstration

- **12 photos libres** (Wikimedia Commons, Openverse), redimensionnées à 640 px.
- **18 requêtes anglaises** annotées : objet, couleur, attribut, race, nourriture,
  paysage, relation ; 2 descriptions de référence par image.
- Licences et auteurs : `data/samples/CREDITS.md`.

##### Limites

- CLIP et BLIP sont pré-entraînés en **anglais** : les requêtes et légendes françaises
  sont moins pertinentes (les libellés de l'interface restent en français).
- Corpus de **12 images** : les scores sont indicatifs et non généralisables.
- **ROUGE-L / token F1** mesurent un chevauchement lexical, pas la fidélité sémantique.
- Sans GPU, BLIP est lent (quelques secondes par image) et un seul modèle lourd est
  gardé en mémoire à la fois.
            """
        )
    st.markdown("##### Reproduire")
    st.code(
        "pip install torch --index-url https://download.pytorch.org/whl/cpu\n"
        "pip install -r requirements.txt\n"
        "pip install -e .\n"
        "python -m clipsearch demo --reset\n"
        "streamlit run app.py",
        language="bash",
    )
    st.caption(
        "Pile technique : Python 3.11, PyTorch (CPU), Hugging Face Transformers, "
        "Streamlit, Pillow, NumPy, Pandas, pytest, Ruff. "
        "Modèles : `openai/clip-vit-base-patch32` et `Salesforce/blip-image-captioning-base`."
    )


def render_footer() -> None:
    st.markdown("---")
    st.caption(
        "Multimodal Image Search – CLIP & BLIP · projet académique local-first · "
        f"[dépôt GitHub]({REPO_URL}) · [crédits des images]({CREDITS_URL}) · licence MIT"
    )


# --------------------------------------------------------------------------- main


def main() -> None:
    st.set_page_config(
        page_title="Multimodal Image Search – CLIP & BLIP",
        page_icon="🔎",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(CSS, unsafe_allow_html=True)
    config = get_config()
    pool = get_pool()
    index = load_index(config)
    manifest = load_manifest(config)

    flash_message = st.session_state.pop("_flash", None)
    if flash_message:
        st.toast(flash_message[0], icon=flash_message[1])

    render_sidebar(config, pool, index)
    render_hero()
    tab_import, tab_search, tab_caption, tab_eval, tab_method = st.tabs(
        [
            "📥 Importer & indexer",
            "🔍 Rechercher",
            "📝 Décrire (BLIP)",
            "📊 Évaluer & comparer",
            "🧠 Méthode",
        ]
    )
    with tab_import:
        render_import_tab(config, pool, index, manifest)
    with tab_search:
        render_search_tab(config, pool, index)
    with tab_caption:
        render_caption_tab(config, pool, index)
    with tab_eval:
        render_eval_tab(config, pool, index, manifest)
    with tab_method:
        render_method_tab()
    render_footer()


if __name__ == "__main__":
    main()
