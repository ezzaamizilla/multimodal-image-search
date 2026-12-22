# Résultats mesurés

Ce document consigne les résultats **réels** du benchmark de démonstration, produits par :

```bash
python -m clipsearch demo --reset
```

## Protocole

| Élément | Valeur |
|---|---|
| Date du rapport (`artifacts/benchmark.json`) | 2026-12-22 23:32:14 UTC |
| Images | 12 photos libres (`data/samples/images/`) |
| Requêtes | 18 requêtes anglaises annotées (`data/samples/manifest.json`) |
| Pertinence | 1 image pertinente par requête (annotations humaines) |
| Descriptions de référence | 2 par image, rédigées pour le projet |
| Modèle CLIP | `openai/clip-vit-base-patch32` (vecteurs 512 dimensions, L2) |
| Modèle BLIP | `Salesforce/blip-image-captioning-base` (`num_beams = 3`, `max_new_tokens = 30`, `no_repeat_ngram_size = 3`) |
| Fusion hybride | α = 0,60 (`s = 0,6 × s_CLIP + 0,4 × s_BLIP`) |
| Matériel | CPU uniquement, PyTorch 2.16.0+cpu, Transformers 5.27.1, Python 3.11.9 |

Le benchmark limite toujours l'évaluation aux images du manifeste via `subset_for_manifest()` :
si d'autres images sont importées dans l'application, elles ne faussent pas les classements.

## Tableau global

| Méthode | Recall@1 | Recall@3 | Recall@5 | MRR | nDCG@5 |
|---|---:|---:|---:|---:|---:|
| CLIP direct | **1.000** | 1.000 | 1.000 | 1.000 | 1.000 |
| Descriptions BLIP | 0.778 | 0.889 | 0.944 | 0.854 | 0.869 |
| Hybride (α = 0.60) | 0.944 | **1.000** | **1.000** | **0.972** | **0.980** |

![Écran Évaluer & comparer](assets/04-evaluer.png)

### Lecture

- **CLIP direct** place l'image pertinente en tête pour les 18 requêtes. Le corpus étant réduit
  à 12 images très distinctes (une seule cible par requête), ce résultat parfait traduit surtout
  la simplicité du jeu, pas une performance à grande échelle.
- **Descriptions BLIP** échoue sur 4 requêtes (14/18 en top-1) : deux concernent la girafe
  (légende « *two gis are standing in a grassy field* » où « giraffes » est mal orthographié),
  une le chat (« *a white cat looking at the camera* » préfère le chien, 2e), une l'éléphant
  (5e). Les légendes décrivent bien la scène mais perdent des détails discriminants
  (couleur, espèce, nombre) et la similarité texte–texte CLIP est moins précise.
- **Hybride** corrige 3 des 4 erreurs de BLIP et ne garde qu'une seule requête hors top-1 :
  « *an animal with a very long neck* » classe l'avion 1er et la girafe 2e (RR = 0,50,
  nDCG@5 = 0,63). Au total, 17 requêtes sur 18 ont l'image pertinente en tête.

## Qualité des légendes BLIP

- **ROUGE-L F1** : 0.5704
- **Token F1** : 0.5889
- **Images évaluées** : 12/12 (aucune légende manquante)

Chaque légende est comparée aux deux descriptions de référence ; la meilleure valeur est retenue.

| Image | Titre | Légende BLIP | Référence retenue | ROUGE-L F1 | Token F1 |
|---|---|---|---|---:|---:|
| giraffe | Girafes dans la savane | two gis are standing in a grassy field | two giraffes standing in a green savanna | 0.400 | 0.400 |
| elephant | Éléphant d'Afrique | an elephant walking across a dry grass field | a large african elephant walking on dry grass | 0.667 | 0.667 |
| cat | Chat blanc | a white cat sitting on top of a tree | a white cat sitting in a tree | 0.889 | 0.889 |
| dog | Golden retriever | a white dog standing in the grass | a golden retriever dog standing on grass | 0.667 | 0.667 |
| bus | Bus londonien à impériale | two double decker buses | a red double-decker bus on a street | 0.444 | 0.444 |
| taxi | Taxis jaunes de New York | a group of yellow taxis driving down a highway | many yellow taxis driving on a city street | 0.545 | 0.545 |
| pizza | Pizza margherita | a pizza sitting on top of a white table | a pizza topped with tomato, mozzarella and basil | 0.250 | 0.250 |
| bicycle | Vélo de ville noir | a bicycle parked on the side of a road | a black bicycle parked on a sidewalk | 0.500 | 0.500 |
| sailboat | Voilier sur un lac | a sailboat on the water with trees in the background | a white sailboat sailing on a lake | 0.444 | 0.444 |
| airplane | Boeing 747 en vol | a plane flying in the sky | a large airplane flying in the sky | 0.571 | 0.571 |
| sunflower | Champ de tournesols | a field of sunflowers | a field of yellow sunflowers | 0.800 | 0.800 |
| mountain | Cervin enneigé | a mountain with a snow covered peak in the background | a snow covered mountain peak | 0.667 | 0.889 |

Les scores lexicaux sont mécaniquement bas quand BLIP reformule (« plane » au lieu de
« airplane », « highway » au lieu de « city street ») ou omet des attributs (« white table »
au lieu de la garniture de la pizza). Ils ne mesurent pas la correction sémantique.

## Détail par requête

Rang du premier résultat pertinent (et top-1 entre parenthèses) ; RR = rang réciproque.

| Requête | Catégorie | CLIP direct | BLIP | Hybride |
|---|---|---|---|---|
| an animal with a very long neck | attribut | 1 (giraffe) | 6 (airplane) — RR 0.17 | 2 (airplane) — RR 0.50 |
| an animal with a trunk and tusks | attribut | 1 (elephant) | 5 (airplane) — RR 0.20 | 1 (elephant) |
| a white cat looking at the camera | couleur | 1 (cat) | 2 (dog) — RR 0.50 | 1 (cat) |
| a golden retriever on the grass | race | 1 (dog) | 1 (dog) | 1 (dog) |
| a red double-decker bus | objet | 1 (bus) | 1 (bus) | 1 (bus) |
| yellow taxis on a city street | couleur | 1 (taxi) | 1 (taxi) | 1 (taxi) |
| a pizza with cheese and basil | nourriture | 1 (pizza) | 1 (pizza) | 1 (pizza) |
| a bicycle parked on the street | objet | 1 (bicycle) | 1 (bicycle) | 1 (bicycle) |
| a sailboat on the water | objet | 1 (sailboat) | 1 (sailboat) | 1 (sailboat) |
| an airplane flying in the sky | objet | 1 (airplane) | 1 (airplane) | 1 (airplane) |
| a field of yellow flowers | paysage | 1 (sunflower) | 1 (sunflower) | 1 (sunflower) |
| a snow-capped mountain | paysage | 1 (mountain) | 1 (mountain) | 1 (mountain) |
| a black city bike with a basket | attribut | 1 (bicycle) | 1 (bicycle) | 1 (bicycle) |
| an italian pizza with melted mozzarella | nourriture | 1 (pizza) | 1 (pizza) | 1 (pizza) |
| a passenger jet in flight | objet | 1 (airplane) | 1 (airplane) | 1 (airplane) |
| two giraffes in the savanna | relation | 1 (giraffe) | 2 (bus) — RR 0.50 | 1 (giraffe) |
| a tall white sailboat with sails | attribut | 1 (sailboat) | 1 (sailboat) | 1 (sailboat) |
| a red bus in a city | couleur | 1 (bus) | 1 (bus) | 1 (bus) |

### Requêtes échouées en mode BLIP

| Requête | Classement BLIP (top-5) | Rang de l'image pertinente |
|---|---|---:|
| an animal with a very long neck | airplane, bus, mountain, bicycle, pizza | 6 (giraffe) |
| an animal with a trunk and tusks | airplane, bus, mountain, bicycle, elephant | 5 (elephant) |
| a white cat looking at the camera | dog, cat, airplane, bus, mountain | 2 (cat) |
| two giraffes in the savanna | bus, giraffe, airplane, elephant, sunflower | 2 (giraffe) |

### Requête échouée en mode hybride

| Requête | Classement hybride (top-5) | Rang de l'image pertinente |
|---|---|---:|
| an animal with a very long neck | airplane, giraffe, mountain, bus, bicycle | 2 (giraffe) |

## Effet du garde-fou anti-répétition BLIP

Lors du premier passage avec `no_repeat_ngram_size` désactivé, BLIP a produit une légende
dégénérée pour le Cervin : « *the matter of matter matter matter matter…* » (30 tokens de
répétition). L'ajout de `no_repeat_ngram_size = 3` (valeur par défaut) corrige cette sortie
(« *a mountain with a snow covered peak in the background* ») et améliore les métriques :

| Configuration | BLIP Recall@1 | BLIP MRR | BLIP nDCG@5 | Hybride MRR | Hybride nDCG@5 | ROUGE-L F1 | Token F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Sans garde-fou (`no_repeat_ngram_size = 0`) | 0.722 | 0.826 | 0.849 | 0.963 | 0.972 | 0.515 | 0.515 |
| **Avec garde-fou (`no_repeat_ngram_size = 3`, retenu)** | **0.778** | **0.854** | **0.869** | **0.972** | **0.980** | **0.570** | **0.589** |

Les autres métriques détaillées de la configuration retenue sont dans `artifacts/benchmark.json`
(généré localement, non versionné).

## Reproduire

```bash
python -m clipsearch demo --reset
# ou, si l'index existe déjà et que seules les métriques sont à recalculer :
python -m clipsearch describe --all
python -m clipsearch evaluate --alpha 0.6
```

Le rapport JSON contient, pour chaque méthode, les métriques globales et le détail par requête
(top-5, scores, rang du premier pertinent, RR, recall par K, nDCG@5), ainsi que le détail des
légendes par image.
