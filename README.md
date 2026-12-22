# Multimodal Image Search – CLIP & BLIP

[![CI](https://github.com/ezzaamizilla/multimodal-image-search/actions/workflows/ci.yml/badge.svg)](https://github.com/ezzaamizilla/multimodal-image-search/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.69-FF4B4B.svg)](https://streamlit.io/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Application **Streamlit** locale-first de recherche d'images par texte : importez un ensemble
d'images, encodez-les avec **CLIP**, recherchez-les avec une phrase, générez des descriptions
avec **BLIP**, comparez trois approches et mesurez leur pertinence sur un jeu annoté.

Projet académique sans coût, exécutable sur CPU, sans envoi d'images vers l'extérieur
(seuls les poids des modèles sont téléchargés depuis Hugging Face au premier lancement).

![Onglet Importer & indexer](docs/assets/01-importer.png)

## Résultats mesurés

Benchmark reproductible exécuté le **2026-12-22** sur CPU avec `python -m clipsearch demo --reset` :
**12 photos libres**, **18 requêtes anglaises** annotées (une image pertinente par requête),
`openai/clip-vit-base-patch32` (512 dimensions) et `Salesforce/blip-image-captioning-base`,
fusion hybride avec **α = 0,60**.

| Méthode | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| CLIP direct | **1.000** | 1.000 | 1.000 | 1.000 | 1.000 |
| Descriptions BLIP | 0.778 | 0.889 | 0.944 | 0.854 | 0.869 |
| Hybride (α = 0.60) | 0.944 | **1.000** | **1.000** | **0.972** | **0.980** |

**Qualité des légendes BLIP** : ROUGE-L F1 = **0.570**, token F1 = **0.589** (12/12 images décrites).

Lecture honnête de ces chiffres :

- Le corpus de 12 images est **petit et facile** : CLIP direct atteint 100 % parce que chaque
  requête vise une seule image très distincte. Ces scores ne sont pas généralisables à grande échelle.
- BLIP décrit correctement la plupart des images mais commet des erreurs (« *two double decker
  buses* », « *a white dog* » pour un golden retriever, « *two gis* » pour les girafes), ce qui
  pénalise le mode « Légendes BLIP » (4 requêtes hors du top-1).
- La fusion hybride combine la robustesse de CLIP et le texte de BLIP : 17 requêtes sur 18 en top-1.
  Seule « *an animal with a very long neck* » place l'avion devant la girafe (girafe 2e).
- Un garde-fou anti-répétition (`no_repeat_ngram_size = 3`) a été ajouté après avoir observé une
  légende BLIP dégénérée sur le Cervin (« *the matter of matter matter…* ») ; il améliore le
  Recall@1 BLIP de 72,2 % à 77,8 %.

Le détail par requête, par image, et la comparaison avant/après garde-fou sont dans
[`docs/RESULTATS.md`](docs/RESULTATS.md).

## Fonctionnalités

- **Importer un ensemble d'images** : jeu de démonstration (12 photos libres), fichiers
  JPG/PNG/WebP/BMP/GIF ou dossier local. Validation Pillow, détection des doublons par SHA-256,
  copie dans une bibliothèque locale et index persistant sur disque.
- **Encoder avec CLIP** : vecteurs d'images 512 dimensions normalisés L2, stockés dans
  `artifacts/index/embeddings.npz` ; réutilisation hors ligne une fois les poids en cache.
- **Rechercher par phrase** : trois modes au choix —
  - **CLIP direct** : similarité cosinus entre la requête et chaque image ;
  - **Légendes BLIP** : chaque légende générée par BLIP est encodée par l'encodeur texte CLIP
    (similarité texte–texte) ;
  - **Hybride** : `α × s_CLIP + (1 − α) × s_BLIP`, α réglable de 0 à 1 (0,60 par défaut).
- **Comparer les résultats** : affichage côte à côte des trois classements pour une même requête,
  avec scores détaillés, légendes BLIP et synthèse top-3, ou vue détaillée d'un seul mode.
- **Décrire avec BLIP** : génération incrémentale des légendes manquantes, galerie d'images décrites,
  encodage automatique des légendes dans l'espace CLIP.
- **Évaluer et mesurer la pertinence** : tableau de bord des prérequis, benchmark complet en un clic
  (import, encodage CLIP, légendes BLIP, métriques), Recall@1/3/5, MRR, nDCG@5, ROUGE-L F1,
  token F1, graphique comparatif, détail par requête, export JSON. L'évaluation porte toujours
  sur les 12 images du manifeste, même si d'autres images ont été importées.
- **Méthode** : onglet dédié expliquant le pipeline, les formules, les métriques et les limites.
- **Ligne de commande** complète : `index`, `status`, `search`, `describe`, `evaluate`, `demo`.
- **Sobriété mémoire** : un seul modèle lourd (CLIP ou BLIP) en mémoire à la fois, déchargement
  explicite, traitement par lots — utilisable sans GPU avec peu de RAM libre.

## Aperçu de l'interface

| Recherche comparative | Évaluer & comparer |
|---|---|
| ![Recherche comparative](docs/assets/02-recherche.png) | ![Évaluer & comparer](docs/assets/04-evaluer.png) |
| **Décrire avec BLIP** | **Méthode** |
| ![Décrire avec BLIP](docs/assets/03-decrire.png) | ![Méthode](docs/assets/05-methode.png) |

Les captures proviennent d'une exécution réelle de l'application avec l'index de démonstration.

## Démarrage rapide

### Prérequis

- Python **3.11** recommandé (≥ 3.10), ~4 Go d'espace disque pour l'environnement virtuel et les poids.
- Connexion Internet au premier lancement pour télécharger les modèles Hugging Face
  (~600 Mo pour CLIP, ~1 Go pour BLIP), puis mise en cache dans `~/.cache/huggingface`.
- Aucun GPU n'est requis ; CUDA/MPS sont détectés automatiquement si disponibles
  (`CLIPSEARCH_DEVICE=auto`).

### Installation

```bash
git clone https://github.com/ezzaamizilla/multimodal-image-search.git
cd multimodal-image-search

python -m venv .venv
# Windows (PowerShell) : .venv\Scripts\Activate.ps1
# macOS / Linux          : source .venv/bin/activate

pip install --upgrade pip
# PyTorch CPU uniquement (plus léger) ; sur une machine avec GPU, installer plutôt le wheel CUDA
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e . --no-deps
```

> Un environnement virtuel dédié est fortement recommandé : le projet n'utilise que le Python
> du `.venv`, jamais les paquets globaux de la machine.

### Lancer le pipeline de démonstration

```bash
python -m clipsearch demo --reset
```

Cette commande importe les 12 photos de `data/samples/`, les encode avec CLIP, génère leurs
légendes avec BLIP, évalue les trois méthodes et écrit `artifacts/index/` et
`artifacts/benchmark.json`. Comptez quelques minutes au premier lancement (téléchargement des
modèles), puis environ une minute sur CPU.

### Lancer l'application

```bash
streamlit run app.py
```

Ouvrez ensuite <http://localhost:8501>. L'application recharge l'index et le rapport de benchmark
présents dans `artifacts/` (dossier ignoré par Git). Sans pipeline préalable, les onglets
**Importer & indexer**, **Décrire (BLIP)** et **Évaluer & comparer** permettent de tout faire
depuis l'interface.

### Docker (optionnel)

```bash
docker build -t multimodal-image-search .
docker run --rm -p 8501:8501 -v multimodal-hf-cache:/root/.cache/huggingface multimodal-image-search
```

L'image expose Streamlit sur le port 8501 avec un `HEALTHCHECK` sur `/_stcore/health`.
Les modèles sont téléchargés au premier usage dans le volume `multimodal-hf-cache`.

## Ligne de commande

Le paquet installé expose la commande `clipsearch` (équivalent à `python -m clipsearch`).

```bash
# Pipeline complet sur le jeu de démonstration (12 images, 18 requêtes)
python -m clipsearch demo --reset

# Importer le jeu de démonstration ou ses propres images (dossier ou fichiers)
python -m clipsearch index --samples
python -m clipsearch index --path ./mes_photos

# État de l'index, liste détaillée des images
python -m clipsearch status -v

# Recherche (modes : clip, blip, hybrid)
python -m clipsearch search "a red double-decker bus" --mode hybrid --alpha 0.6 --top-k 5
python -m clipsearch search "a red double-decker bus" --mode clip --json

# Générer les légendes BLIP manquantes (--all pour tout régénérer)
python -m clipsearch describe

# Évaluer les trois méthodes et exporter le rapport
python -m clipsearch evaluate --alpha 0.6 --output artifacts/benchmark.json
```

## Méthode et métriques

```text
s_CLIP(q, i)    = cos(f_texte(q), f_image(i)) = f_texte(q) · f_image(i)
s_BLIP(q, i)    = cos(g_texte(q), g_texte(c_i))        avec c_i = BLIP(i)
s_hybride(q, i) = α · s_CLIP(q, i) + (1 − α) · s_BLIP(q, i)   (α = 0,6 par défaut)
```

- **Recall@K** : proportion d'images pertinentes dans le top-K, moyennée sur les requêtes.
- **MRR** : moyenne de l'inverse du rang du premier résultat pertinent (0 si absent).
- **nDCG@5** : qualité du classement binaire pondérée par `1 / log2(rang + 1)`, normalisée par l'idéal.
- **ROUGE-L F1 / token F1** : chevauchement lexical entre la légende BLIP et la meilleure des deux
  descriptions de référence, mots vides anglais retirés (mesure de surface, pas de fidélité sémantique).

Les légendes BLIP sont générées avec `num_beams = 3`, `max_new_tokens = 30` et
`no_repeat_ngram_size = 3`. Si une image n'a pas de vecteur de légende, la fusion hybride se
rabat sur CLIP pour cette image. L'architecture détaillée, le format de l'index et le protocole
d'évaluation sont décrits dans [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md).

### Configuration (variables d'environnement, toutes optionnelles)

| Variable | Défaut | Rôle |
|---|---|---|
| `CLIPSEARCH_DATA_DIR` | `data` | Dossier des données (manifeste, crédits, images) |
| `CLIPSEARCH_ARTIFACTS_DIR` | `artifacts` | Dossier de l'index, de la bibliothèque et des rapports |
| `CLIPSEARCH_CLIP_MODEL` | `openai/clip-vit-base-patch32` | Modèle CLIP |
| `CLIPSEARCH_BLIP_MODEL` | `Salesforce/blip-image-captioning-base` | Modèle BLIP |
| `CLIPSEARCH_DEVICE` | `auto` | `auto`, `cpu`, `cuda` ou `mps` |
| `CLIPSEARCH_BATCH_SIZE` | `8` | Taille des lots d'encodage / génération |
| `CLIPSEARCH_BLIP_MAX_TOKENS` | `30` | Nombre maximal de nouveaux tokens par légende |
| `CLIPSEARCH_BLIP_BEAMS` | `3` | Nombre de faisceaux de la génération BLIP |
| `CLIPSEARCH_BLIP_NO_REPEAT_NGRAM` | `3` | Garde-fou anti-répétition (`0` pour désactiver) |

## Structure du dépôt

```text
multimodal-image-search/
├── app.py                      # Interface Streamlit (5 onglets, ModelPool)
├── src/clipsearch/
│   ├── config.py               # Settings, chemins, variables d'environnement
│   ├── models.py               # ClipEncoder, BlipCaptioner, release_models
│   ├── index.py                # ImageIndex : import, persistance, recherche
│   ├── dataset.py              # Manifeste étiqueté et import dédupliqué
│   ├── evaluation.py           # Métriques, benchmark, subset_for_manifest
│   └── cli.py                  # Commandes index/status/search/describe/evaluate/demo
├── data/samples/               # 12 photos libres, manifest.json, CREDITS.md
├── docs/
│   ├── ARCHITECTURE.md         # Architecture, formats, protocole, config, tests
│   ├── RESULTATS.md            # Résultats détaillés du benchmark réel
│   └── assets/                 # Captures d'écran de l'application
├── tests/                      # 80 tests (78 rapides + 2 réels optionnels)
├── .github/workflows/ci.yml    # CI : Ruff, pytest, py_compile, Docker
├── .streamlit/config.toml      # Thème Streamlit
├── Dockerfile / .dockerignore
├── pyproject.toml / requirements.txt
├── CHANGELOG.md
└── LICENSE
```

## Tests et qualité

```bash
# Suite rapide : aucun téléchargement de modèle (faux encodeurs, images synthétiques)
pytest

# Tests réels optionnels (CLIP + BLIP en cache, exécution CPU)
CLIPSEARCH_RUN_SLOW=1 pytest -m slow       # bash
$env:CLIPSEARCH_RUN_SLOW = "1"; pytest -m slow   # PowerShell

# Style et format
ruff check src tests app.py
ruff format --check src tests app.py
python -m py_compile app.py
```

État vérifié localement : **78 passed, 2 skipped** pour la suite rapide, **80 passed** avec
`CLIPSEARCH_RUN_SLOW=1`, Ruff et format propres, application testée dans un navigateur réel
(recherche soumise via l'interface, aucune erreur console). La CI GitHub Actions rejoue Ruff,
`pytest`, la compilation de `app.py` et construit l'image Docker.

## Limites connues

- **Anglais** : CLIP et BLIP sont pré-entraînés en anglais ; les requêtes et légendes sont en
  anglais. Les libellés de l'interface sont en français, mais une requête française donne des
  résultats moins pertinents.
- **Corpus minuscule** : 12 images et 18 requêtes, une seule image pertinente par requête.
  Les scores sont des indicateurs de fonctionnement, pas une évaluation à grande échelle.
- **Légendes imparfaites** : BLIP base se trompe parfois sur le nombre, la couleur ou l'espèce
  (« *two gis* » pour les girafes, « *a white dog* » pour le golden retriever). Le mode BLIP
  hérite de ces erreurs ; l'hybride les atténue sans les éliminer.
- **Métriques lexicales** : ROUGE-L et token F1 mesurent un chevauchement de mots, pas la
  fidélité sémantique d'une description.
- **Matériel** : sans GPU, la génération BLIP prend quelques secondes par image ; les deux modèles
  ne sont jamais chargés simultanément (RAM limitée).
- **Portée** : application locale mono-utilisateur sans authentification ; l'index vit dans
  `artifacts/` (ignoré par Git) et n'est pas partagé entre machines.

## Crédits et licence

- Les 12 photos de démonstration sont des œuvres libres (Wikimedia Commons, Openverse) :
  auteurs, licences et liens sources dans [`data/samples/CREDITS.md`](data/samples/CREDITS.md).
- Requêtes et descriptions de référence rédigées pour ce projet académique.
- Modèles : [openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)
  et [Salesforce/blip-image-captioning-base](https://huggingface.co/Salesforce/blip-image-captioning-base).
- Code publié sous licence [MIT](LICENSE).
