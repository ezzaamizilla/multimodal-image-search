# Changelog

Toutes les évolutions notables du projet sont consignées dans ce fichier.
Le format s'inspire de [Keep a Changelog](https://keepachangelog.com/fr/1.1.0/)
et le projet suit le [versionnage sémantique](https://semver.org/lang/fr/).

## [1.0.0] - 2026-12-23

### Ajouté

- Interface Streamlit en cinq onglets : import et encodage, recherche, descriptions
  BLIP, évaluation comparative, méthode.
- Encodage d'images avec CLIP (`openai/clip-vit-base-patch32`, vecteurs 512 dimensions
  normalisés L2) et index persistant (`metadata.json`, `embeddings.npz`,
  `caption_embeddings.npz`, copie des images dans `artifacts/library/`).
- Génération de légendes anglaises avec BLIP (`Salesforce/blip-image-captioning-base`),
  avec garde-fou anti-répétition (`no_repeat_ngram_size = 3`) contre les boucles de
  génération observées sur les images difficiles.
- Trois modes de recherche : CLIP direct, légendes BLIP encodées dans l'espace texte
  CLIP, fusion hybride `α × CLIP + (1 − α) × légende` (α = 0,6 par défaut).
- Benchmark reproductible : 12 photos libres, 18 requêtes anglaises annotées,
  Recall@1/3/5, MRR, nDCG@5, ROUGE-L F1 et token F1.
- Interface en ligne de commande : `index`, `status`, `search`, `describe`,
  `evaluate`, `demo`.
- Tests unitaires avec faux encodeurs et images synthétiques (76 tests rapides),
  tests réels optionnels marqués `slow`.
- Intégration continue GitHub Actions (Ruff, pytest, construction Docker) et
  image Docker pour lancer l'application.
- Documentation : README, architecture, résultats mesurés, crédits des images.

[1.0.0]: https://github.com/ezzaamizilla/multimodal-image-search/releases/tag/v1.0.0
