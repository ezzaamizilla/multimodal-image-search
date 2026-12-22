# Architecture

Ce document décrit l'organisation du code, le format de l'index, le protocole
d'évaluation et les choix techniques liés aux contraintes matérielles (pas de GPU,
RAM limitée).

## 1. Vue d'ensemble

```text
                ┌──────────────────────────────┐
  images ──────▶│  ImageIndex (index.py)       │
  (upload,      │  SHA-256, copie, métadonnées │
   dossier,     └──────────────┬───────────────┘
   manifeste)                 │
                              ▼
        CLIP image encoder ──▶ embeddings.npz (n × 512, norme L2 = 1)
                              │
   requête texte ──▶ CLIP text encoder ──▶ similarité cosinus ──▶ classement CLIP
                              │
        BLIP ──▶ légendes c_i ──▶ CLIP text encoder ──▶ caption_embeddings.npz
                              │
                              ▼
             fusion hybride : α·s_CLIP + (1 − α)·s_BLIP
                              │
                              ▼
        evaluation.py : Recall@K, MRR, nDCG@5, ROUGE-L F1, token F1
                              │
                              ▼
                 artifacts/benchmark.json
```

L'application Streamlit (`app.py`) et la CLI (`clipsearch.cli`) réutilisent le même
cœur métier : aucun calcul n'est dupliqué dans l'interface.

## 2. Modules

| Module | Rôle |
|---|---|
| `clipsearch/config.py` | `Settings` immuable, chemins `data/` et `artifacts/`, variables `CLIPSEARCH_*`, modèles par défaut. |
| `clipsearch/models.py` | `ClipEncoder`, `BlipCaptioner` (génération à faisceaux avec garde-fou anti-répétition), normalisation L2, choix du périphérique, `release_models`. Imports PyTorch/Transformers paresseux. |
| `clipsearch/index.py` | `ImageIndex` : import dédupliqué, persistance atomique, encodage par lots, légendes, embeddings de légendes, recherche `clip` / `blip` / `hybrid`. |
| `clipsearch/dataset.py` | Lecture et validation du manifeste JSON étiqueté, import des images avec `source_id`. |
| `clipsearch/evaluation.py` | Métriques de classement, métriques lexicales, benchmark des trois approches, vue limitée au manifeste. |
| `clipsearch/cli.py` | Commandes `index`, `status`, `search`, `describe`, `evaluate`, `demo`. |
| `app.py` | Interface Streamlit en cinq onglets et pool de modèles à un seul modèle en mémoire. |

Les modèles lourds ne sont jamais importés au chargement du paquet : `torch` et
`transformers` ne sont chargés que dans `ClipEncoder.load()` et `BlipCaptioner.load()`.
Les tests unitaires injectent des faux encodeurs (interface `ImageEncoder` / `Captioner`).

## 3. Format de l'index

L'index vit dans `artifacts/` (ignoré par Git) :

```text
artifacts/
├── library/                 # copies des images importées : <sha256[:16]>.<ext>
├── index/
│   ├── metadata.json        # version, date, modèle CLIP, liste des ImageRecord
│   ├── embeddings.npz       # id -> vecteur image CLIP (float32, dim 512)
│   └── caption_embeddings.npz  # id -> vecteur texte CLIP de la légende BLIP
└── benchmark.json           # dernier rapport d'évaluation (généré)
```

- **Identifiant** : les 16 premiers caractères hexadécimaux du SHA-256 des octets de
  l'image. Deux fichiers de même contenu partagent donc le même identifiant : les
  doublons sont détectés sans comparaison perceptuelle. Réimporter une image déjà
  connue avec un `source_id` ou un `title` complète ses métadonnées sans la dupliquer.
- **Validation** : Pillow ouvre l'image, vérifie son intégrité (`verify()`) et son
  format (JPEG, PNG, WebP, BMP, GIF). Un fichier invalide est signalé sans interrompre
  le lot.
- **Écritures atomiques** : `metadata.json` et les `.npz` sont écrits dans un fichier
  temporaire puis remplacés. Un tableau vide supprime le `.npz` correspondant.
- **`ImageRecord`** : `id`, `filename`, `stored_name`, `sha256`, `size_bytes`,
  `width`, `height`, `added_at`, `embedding_dim`, `caption`, `caption_model`,
  `caption_generated_at`, `source_id`, `title`.

L'index mémorise le modèle CLIP utilisé (`embedding_model_id`). Toute tentative
d'encoder ou de rechercher avec un autre modèle lève `ModelMismatchError` : les
vecteurs de deux espaces CLIP différents ne sont pas comparables.

## 4. Recherche

Soit `q` la requête et `i` une image :

- **CLIP direct** : `s_CLIP(q, i) = f_texte(q) · f_image(i)`. Les vecteurs CLIP
  étant normalisés L2, le produit scalaire est le cosinus.
- **Légendes BLIP** : `c_i = BLIP(i)` (phrase anglaise, `num_beams = 3`,
  `max_new_tokens = 30`, `no_repeat_ngram_size = 3` pour éviter les boucles de
  répétition), puis `s_BLIP(q, i) = g_texte(q) · g_texte(c_i)`. Ce mode n'est
  disponible que pour les images décrites ET dont la légende a été encodée dans
  l'espace texte CLIP.
- **Hybride** : `s = α · s_CLIP + (1 − α) · s_BLIP`, avec `α ∈ [0, 1]`
  (0,6 par défaut). Si une image n'a pas de vecteur de légende, `s_BLIP` prend la
  valeur de `s_CLIP` pour cette image : la fusion se rabat sur CLIP sans erreur.
- **Départage** : à score égal, tri par nom de fichier (minuscules) puis identifiant.
- **Encodage automatique** : en mode `blip` ou `hybrid`, si des légendes existent
  sans vecteur, `search()` appelle `ensure_caption_embeddings()` avec l'encodeur
  fourni. En mode `clip`, aucun encodage de légende n'est déclenché.

Les calculs de classement sont vectorisés : `ranked_scores()` calcule la matrice
`(n_requêtes × n_images)` en un produit matriciel, ce qui permet au benchmark
d'encoder les 18 requêtes en un seul appel.

## 5. Protocole d'évaluation

Le manifeste (`data/samples/manifest.json`) contient :

- `images[]` : `id`, `file`, `title`, `reference_captions` (2 par image), `credit`,
  `source_url` ;
- `queries[]` : `query` (anglais), `relevant` (liste d'identifiants d'images),
  `category`.

Chaque requête du jeu de démonstration a une seule image pertinente ; les fonctions
de métriques acceptent néanmoins plusieurs images pertinentes.

| Métrique | Définition |
|---|---|
| Recall@K | `|pertinents ∩ top-K| / |pertinents|`, moyenne sur les requêtes |
| MRR | moyenne de `1 / rang du premier pertinent` (0 si aucun) |
| nDCG@5 | `DCG@5 / IDCG@5` avec gain binaire et remise `1 / log2(rang + 1)` |
| ROUGE-L F1 | F1 de la longueur de la plus longue sous-séquence commune de mots significatifs |
| Token F1 | F1 sur les multi-ensembles de mots significatifs (chevauchement) |

Pour ROUGE-L et token F1, le texte est minusculisé, découpé en `[a-z0-9]+`, les mots
vides anglais et les lettres isolées sont retirés (les chiffres sont conservés).
Chaque légende BLIP est comparée à chacune des descriptions de référence ; la
meilleure valeur est retenue, puis les scores sont moyennés sur les images.

`subset_for_manifest(index, manifest)` construit une vue en lecture seule limitée
aux images du manifeste : si l'utilisateur a importé d'autres images dans
l'application, le benchmark reste calculé sur les 12 images de démonstration.
Les écritures disque de cette vue sont neutralisées.

Le rapport `artifacts/benchmark.json` contient : date, `alpha`, modèle CLIP, `k_values`,
`query_count`, `image_count`, pour chaque méthode (`available`, `label`, `error`,
`metrics`, `eligible_images`, `per_query` avec top-5, scores, rang du premier
pertinent, RR, recall par K, nDCG@5), et le détail des légendes (`per_image`).

## 6. Gestion de la mémoire (CPU)

La machine de développement n'a ni GPU ni beaucoup de RAM libre. Trois mesures
limitent l'empreinte :

1. **Modèles séquentiels** : la CLI décharge CLIP (`release_models`) avant de charger
   BLIP, puis recharge CLIP pour l'évaluation. Dans Streamlit, `ModelPool` ne garde
   qu'un modèle lourd à la fois : demander BLIP décharge CLIP, et inversement.
2. **Lots paramétrables** : `CLIPSEARCH_BATCH_SIZE` (8 par défaut) et
   `CLIPSEARCH_BLIP_MAX_TOKENS` / `CLIPSEARCH_BLIP_BEAMS` /
   `CLIPSEARCH_BLIP_NO_REPEAT_NGRAM` (30 / 3 / 3 par défaut).
3. **Cache Hugging Face unique** : les poids sont téléchargés une seule fois dans le
   cache standard (`~/.cache/huggingface`), puis réutilisés hors ligne.

`release_models()` appelle `unload()` sur chaque modèle, force `gc.collect()` et vide
le cache CUDA s'il existe.

## 7. Configuration

Variables d'environnement reconnues (toutes optionnelles) :

| Variable | Défaut |
|---|---|
| `CLIPSEARCH_DATA_DIR` | `data` |
| `CLIPSEARCH_ARTIFACTS_DIR` | `artifacts` |
| `CLIPSEARCH_CLIP_MODEL` | `openai/clip-vit-base-patch32` |
| `CLIPSEARCH_BLIP_MODEL` | `Salesforce/blip-image-captioning-base` |
| `CLIPSEARCH_DEVICE` | `auto` (`cuda`, `mps` ou `cpu`) |
| `CLIPSEARCH_BATCH_SIZE` | `8` |
| `CLIPSEARCH_BLIP_MAX_TOKENS` | `30` |
| `CLIPSEARCH_BLIP_BEAMS` | `3` |
| `CLIPSEARCH_BLIP_NO_REPEAT_NGRAM` | `3` (`0` désactive le garde-fou anti-répétition) |

## 8. Tests

- `tests/conftest.py` : `FakeEncoder` (vecteurs 4D déduits de la couleur moyenne) et
  `FakeCaptioner` (légende déduite de la couleur dominante), images unies, index et
  manifeste temporaires.
- `tests/test_index.py` : import, doublons, erreurs, persistance, suppression,
  encodage par lots, légendes, filtrage par identifiants, recherche et ses erreurs.
- `tests/test_evaluation.py` : métriques isolées sur des cas calculés à la main,
  évaluation des légendes, benchmark des trois modes, vue de sous-ensemble.
- `tests/test_dataset.py` : validation du manifeste (cas d'erreur inclus) et import
  idempotent ; vérifie aussi l'intégrité du manifeste livré (12 images, 18 requêtes).
- `tests/test_models.py` : normalisation, périphérique, déchargement ; deux tests
  réels optionnels marqués `slow` et conditionnés par `CLIPSEARCH_RUN_SLOW=1`.
- `tests/test_cli.py` : commandes sans modèles (`index --no-embed`, `status`, aide).

La CI GitHub Actions exécute Ruff (lint + format), la compilation de `app.py` et
`pytest` sans aucun téléchargement de modèle.
