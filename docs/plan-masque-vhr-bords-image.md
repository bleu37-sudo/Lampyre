# Plan d'implémentation — Masque VHR, répartition des tuiles selon la VRAM et bords de l'image

Révision du 15/12/2026 : revue critique du plan initial, intégration de ce qui
est déjà livré (masque automatique, tuiles adaptatives à la netteté) et ajout
d'une **répartition des tuiles pilotée par la VRAM réellement disponible**.

## 0. État d'avancement

| Sujet | État |
| --- | --- |
| Recommandation unique (`balanced`) pour le serveur, le Mode Auto et le fallback sans callback | **Livré** (`recommended_proposal_index`) |
| Mode Auto (`hr_mask_selection_auto`) + case dans la barre d'outils | **Livré**, actif par défaut à la demande de l'utilisateur |
| Masque automatique qui suit la forme de chaque région (plus de rectangle englobant) | **Livré** |
| Tuiles HR sans masque natif, détail plafonné, zones floues sans génération | **Livré** |
| Reformulation des longs prompts (`prompt_condense`) | **Livré** |
| Masque utilisateur autoritatif | À faire (§ 5) |
| Conservation du VHR en pleine résolution (`hr_preserve_vhr_on_native`) | À faire (§ 7) |
| **Répartition des tuiles selon la VRAM** | À faire (§ 8), **prioritaire** |
| Géométrie des tuiles classiques et alpha net aux bords physiques | À faire (§ 9 et 10) |

Référence actuelle : `259 passed, 20 subtests passed`, Ruff OK.

## 1. Revue critique du plan initial

### 1.1. Affirmations inexactes

1. **« Suppression déterministe de texte » (§ 3.4, 5.3, 11.2)** : ce chemin
   n'existe pas dans le code (aucun module OpenCV ni sortie dédiée). Il venait
   d'une tentative annulée. Toutes les références sont retirées.
2. **« Le moteur utilise déjà le masque peint pour une suppression » (§ 3.2)** :
   faux. Avec un masque peint, le masque VHR reste un masque de différences
   *limité* au masque peint, quelle que soit la retouche.
3. **Tuiles partielles (§ 8)** : en VHR, les tuiles sont déjà pleine taille
   grâce à l'ancrage `focus_center` (dernière tuile `6928–7952` pour 7952 px).
   Le problème ne concerne que les **tuiles classiques sans masque**
   (dernière tuile `7424–7952`, soit 528 px). En revanche, la grille VHR
   centrée crée des chevauchements irréguliers (392 px au lieu de 96), donc du
   calcul gaspillé : c'est la répartition VRAM (§ 8) qui doit la remplacer.
4. **Poids de fusion aux bords (§ 9.1)** : `blend_weight_map()` met déjà un poids
   de 1 sur un côté sans tuile voisine, donc sur un bord physique. Le vrai
   défaut est l'**alpha** : un masque collé au bord gauche vaut 176/255 au
   pixel 0 après dilatation + flou (mesuré). Le § 10 est conservé et précisé.
5. **Valeurs par défaut (§ 4.3, 11.1)** : le plan imposait `False` pour le Mode
   Auto ; l'utilisateur a demandé le masque automatique, il est donc `True`.
   `hr_preserve_vhr_on_native` reste `False`.
6. **Référence de tests (§ 16)** : 253 → 259 tests aujourd'hui.

### 1.2. Manques

1. **Aucune prise en compte de la VRAM.** Le dimensionnement actuel est fragile
   sur les petites cartes :
   - la VRAM libre est mesurée **avant** `load_model()` dans
     `editing.edit_image()` : au premier rendu, la taille de tuile est choisie
     sur une VRAM qui sera ensuite occupée par le modèle ;
   - `_auto_hq_tile_side()` est une table de seuils fixe, indépendante du format
     des poids, du tuilage VAE et de la taille vue par Qwen3-VL ;
   - `estimate_dit_activation_mb()` est calibrée en NF4 avec VAE tuilé : elle
     sous-estime le pic BF16 de 44 % à 1024 px (mesures § 8.2) ;
   - un OOM sur une tuile VHR relance **toutes** les tuiles à la taille
     inférieure (`run_selective_hr_tiles` repart de zéro) : travail perdu,
     graines décalées ;
   - la passe globale (1024 px) n'a aucun budget : sur 6 Go elle peut échouer
     avant même les tuiles ;
   - sous 512 px, aucune solution : l'édition échoue au lieu de se dégrader.
2. **Le masque utilisateur autoritatif (§ 5) ignorait le halo** d'un sujet flou :
   un masque peint au ras de la silhouette laisse un contour fantôme. Il faut
   l'étendre par la frange faible connexe, comme le masque automatique.
3. **Pas d'ordre de priorité entre tâches** : refaire la géométrie VHR avant le
   planificateur VRAM serait du travail jeté.

### 1.3. Ce qui reste valable

Priorité du masque utilisateur, Mode Auto non bloquant, décision VHR unique,
alpha net aux bords, isolation des chemins `standard`/`tiles`, corpus d'images
de référence et stratégie anti-régression.

## 2. Objectifs mis à jour

1. Un masque utilisateur non vide est la source autoritative du masque VHR,
   étendue à la frange floue du sujet retouché.
2. Sans masque, le Mode Auto choisit le masque recommandé sans attente.
3. Une option peut forcer le VHR même sans réduction nécessaire.
4. **La taille, le nombre et la position des tuiles générées s'adaptent à la
   VRAM disponible ; un manque de VRAM dégrade la qualité au lieu de faire
   échouer le rendu.**
5. Les tuiles classiques sont ancrées aux bords et les pixels sélectionnés au
   bord de l'image sont opaques.

## 3. État actuel à préserver

- Modes `standard`, `tiles`, `global_then_hr_tiles` et politiques de
  résolution `ask`, `resize`, `tiles`, `native`.
- Passe globale unique ; aucune tuile ne reçoit le prompt utilisateur.
- Tuiles VHR **sans masque natif** (sinon FIBO réinvente la zone : fantômes,
  textes) et détail plafonné au niveau de l'original voisin.
- Zones floues traitées sans génération (agrandissement + grain d'origine).
- Fusion en bandes de 256 px avec cache disque, annulation entre tuiles,
  conservation alpha/métadonnées PNG/dimensions natives.
- API `/api/edit/mask-approval` pour le mode manuel.

## 4. Configuration

| Clé | Type | Défaut | Effet |
| --- | --- | --- | --- |
| `hr_mask_selection_auto` | booléen | `True` (livré) | Choisit la proposition recommandée sans attente |
| `prompt_condense` | booléen | `True` (livré) | Reformule les prompts libres de plus de 20 mots |
| `hr_preserve_vhr_on_native` | booléen | `False` | Force le VHR même sans réduction |
| `hr_tile_vram_margin_mb` | entier | `0` = auto | Marge de sécurité VRAM imposée par l'utilisateur |

`hq_tile_side` garde sa sémantique : `0` = planification automatique (§ 8),
une valeur explicite devient un **plafond**, pas une obligation (elle est
réduite si le budget ne la permet pas, avec un message de journal).

## 5. Masque utilisateur autoritatif

### 5.1. Sélection

Dans `run_global_then_hr_edit()` :

- si `has_mask_pixels` : construire `selection`/`alpha` depuis le masque
  utilisateur, sans `compute_change_mask_proposals()` ni callback ;
- étendre la sélection par la **frange faible connexe** du masque de
  différences, bornée à `2,5 × rayon grossier` hors du masque peint (même
  mécanisme que le masque automatique), pour couvrir le halo d'un sujet flou ;
- méthode enregistrée : `user_mask_authoritative`.

### 5.2. Collage

- alpha > 0 : passe globale recalée en teinte (`match_low_frequency_tone`) ;
- alpha = 0 : original natif strictement inchangé ;
- aucune modification extérieure à la sélection étendue ne peut devenir visible.

## 6. Sélection automatique du masque (livré)

- Auto : `recommended_proposal_index()` → aucun événement `mask_proposals`,
  journal `[VHR MASQUE AUTO]`, statistiques `mask_selection` et
  `mask_proposal`.
- Manuel : événements et attente inchangés ; `recommended` publié par le
  serveur = même index.
- Reste à faire : libellé de progression « masque choisi automatiquement »
  côté frontend.

## 7. Conservation du VHR en pleine résolution

Décision unique partagée par `resolve_edit_mode()`,
`_resolve_request_edit_mode()`, `build_resolution_estimate()`,
`estimate_processing_resolution()` et `prepare_edit_resolution()` :

1. mode explicite `global_then_hr_tiles` ;
2. `hr_preserve_vhr_on_native` ;
3. seuil `hr_auto_enabled` ;
4. promotion si une zone dépasse `adaptive_max_side` ;
5. mode demandé.

Garde-fous : ne jamais contourner `resize`, les limites de pixels de l'API,
le fallback VHR ni l'alignement GPU.

## 8. Répartition des tuiles selon la VRAM (prioritaire)

### 8.1. Principe

Depuis les tuiles adaptatives, **seules les tuiles de zones nettes appellent
FIBO**. Les zones floues ne consomment aucune VRAM. Le planificateur ne
répartit donc que la **zone à générer** `G = sélection ∩ zones nettes`, et
traite tout le reste sur CPU, en bandes, sans grille.

```text
passe globale ─► masque ─► carte de netteté ─► G
                                  │
                budget VRAM ─► taille par composante ─► tuiles couvrant G
                                  │
              exécution tuile par tuile ─► mesure du pic ─► recalibrage
                                  │ OOM
                      replanification du reste uniquement
```

### 8.2. Mesures de référence

RTX 5090, BF16 résident (`cuda_direct`), 4 étapes, prompt de détail, sans
masque natif. Pic = `max_memory_allocated` moins les poids résidents
(24 304 Mio).

| Côté | Pic mesuré | Estimation actuelle | Temps | µs / px utile* |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 651 Mio | 957 Mio | ~1,5 s | — |
| 640 | 1 007 Mio | 1 046 Mio | 2,0 s | 6,6 |
| 768 | 1 443 Mio | 1 154 Mio | 2,9 s | **6,4** |
| 1024 | 2 550 Mio (VAE non tuilé) | 1 429 Mio | 6,0 s | 6,9 |
| 1280 | 2 215 Mio (VAE tuilé) | 1 783 Mio | 11,3 s | 8,0 |

\* surface utile = `(côté − 96)²`, chevauchement déduit.

Enseignements :

- le **décodage VAE domine le pic** : 1280 px avec VAE tuilé coûte moins que
  1024 px sans tuilage (vérifié : `use_tiling=True` avec
  `tile_sample_min_size=1024`, donc une tuile de 1024 px est décodée d'un bloc).
  Abaisser ce seuil à 512 px pour les tuiles VHR est le levier le plus
  rentable. Le couple *(côté, tuilage VAE)* doit être planifié ensemble, avec
  la même fonction que l'exécution (`decide_vae_tiling`, aujourd'hui inactive
  sans gestionnaire Low-VRAM) ;
- l'estimation actuelle est fausse dans les deux sens : elle ne peut pas servir
  seule de garde-fou ;
- **768 px** offre le meilleur débit, **1024 px** le meilleur contexte ; au-delà
  l'attention devient coûteuse ;
- sous ~640 px, le contexte vu par FIBO devient pauvre : 512 px est le
  plancher de qualité.

### 8.3. Budget VRAM

Mesuré **après** le chargement du modèle et **après** la passe globale suivie
de `flush_vram()`, jamais avant :

```text
libre_utilisable = mem_get_info().free + (memory_reserved − memory_allocated)
plafond          = _vram_cap_mb − memory_allocated      (si un plafond est actif)
budget           = min(libre_utilisable, plafond) − marge
marge            = hr_tile_vram_margin_mb, sinon max(512 Mio, 6 % de la VRAM totale)
```

- Avec le gestionnaire Low-VRAM (streaming des blocs DiT), la VRAM libre
  instantanée fluctue : le budget d'activation est
  `manager.budget.working_vram_mb`, borné par la mesure ci-dessus.
- Sous Windows (WDDM), dépasser la VRAM ne provoque pas toujours un OOM mais un
  débordement très lent en mémoire partagée : la marge est obligatoire et le
  plafond de l'allocateur doit être respecté.
- Le budget est relu avant chaque tuile : si une autre application a pris de la
  VRAM, le reste est replanifié.

### 8.4. Modèle de coût

`cout(côté, vae_tuilé, format_poids, taille_qwen)` :

1. table de calibration par carte, si elle existe :
   `data/tile_vram_calibration.json` (clé : nom GPU + format de poids + dtype),
   produite par un nouveau script `scripts/calibrate_tile_vram.py` (§ 8.10) ;
2. sinon, modèle par défaut recalé sur les mesures du § 8.2 et sur les deux
   points NF4 existants, avec un terme VAE séparé ;
3. **recalibrage en ligne** : après chaque tuile générée,
   `ratio = pic_mesuré / pic_prévu` ; le facteur appliqué aux tuiles suivantes
   est le maximum observé (prudence), jamais inférieur à 1,0 après un OOM.

Leviers secondaires, par ordre de coût en qualité :

1. activer le tuilage VAE (gain important, perte quasi nulle) ;
2. réduire `text_encoder_image_size` de Qwen3-VL (ex. 384 px) ;
3. réduire le côté de la tuile.

### 8.5. Choix de la taille

Pour chaque composante connexe de `G` (dilatée de 64 px de contexte) :

1. candidats : multiples de 64 de 512 à `min(model_max_side, 1280)` ;
2. faisables : `cout × facteur ≤ budget` (avec le meilleur réglage VAE/Qwen) ;
3. pour chaque candidat faisable, nombre de tuiles `k` nécessaires et temps
   estimé `k × temps(côté)` ;
4. choisir le temps minimal parmi les côtés ≥ 768, sinon le plus grand côté
   faisable ;
5. **resserrage** : à `k` tuiles fixées par axe, réduire le côté au minimum qui
   couvre encore la composante :
   `côté' = align16(ceil((L + (k − 1) × chevauchement) / k))`.
   Même nombre de tuiles, moins de VRAM et de temps ;
6. si aucun côté ≥ 512 n'est faisable : **aucune tuile générée**. Toute la
   sélection passe par le chemin déterministe (agrandissement + grain), avec le
   journal `[VHR VRAM] budget X Mo < coût minimal Y Mo : restitution sans
   génération`. Le rendu aboutit toujours.

La passe globale suit la même règle : si `cout(hr_global_max_side)` dépasse le
budget, son côté est réduit jusqu'à 512 px ; en dessous, le comportement
actuel (relâchement du plafond puis erreur OOM explicite) est conservé.

### 8.6. Placement

- Tuiles réparties **uniformément** sur la boîte de chaque composante, toutes de
  même taille, ancrées dans l'image (jamais de tuile partielle), chevauchement
  ≥ `hq_overlap_px` ; cela remplace la grille centrée globale du VHR.
- Deux composantes proches dont les boîtes se recouvrent sont fusionnées.
- Ordre d'exécution : de la plus grande surface nette à la plus petite, pour
  qu'une annulation ou un OOM touche les zones les moins visibles.
- Graine par tuile dérivée de sa **position** (et non de son index) : une
  replanification ne change pas le rendu des tuiles déjà faites.
- La fusion par bandes existante est conservée ; les poids de fusion acceptent
  des tuiles de tailles différentes (une carte de poids par tuile).

### 8.7. Exécution et OOM

1. Avant chaque tuile : relire le budget ; replanifier le reste s'il a baissé.
2. OOM sur une tuile :
   - `flush_vram()`, facteur de coût × 1,25, côté courant marqué infaisable ;
   - les patches terminés restent dans le cache disque ;
   - seule la partie de `G` non encore couverte est replanifiée.
3. Deux OOM consécutifs au plancher : les tuiles restantes passent en chemin
   déterministe (si `hq_fallback_to_current`), sinon l'OOM est propagé.
4. `LowVRAMManager.downgrade_after_oom()` reste appelé ; le budget est relu
   après le changement de profil.

### 8.8. Ce qu'il ne faut pas faire

- **Lots de plusieurs tuiles** : avec FIBO, une liste d'images signifie
  *plusieurs références pour une même retouche*, pas un lot. `hq_tile_batch_size`
  reste à 1.
- Partager les embeddings du prompt entre tuiles : Qwen3-VL encode le texte
  **avec l'image de la tuile** ; le cache ne sert qu'aux multi-rendus.
- Réduire le nombre d'étapes pour gagner de la VRAM : le pic ne dépend pas du
  nombre d'étapes.

### 8.9. Télémétrie

`last_hq_stats["tile_plan"]` :

- `budget_mb`, `margin_mb`, source du budget (`free`, `cap`, `lowvram`) ;
- `cost_model` (`calibration`, `default`) et facteur de recalibrage final ;
- par composante : côté, tuilage VAE, taille Qwen, nombre de tuiles ;
- `generated_tiles`, `deterministic_tiles`, `replans`, `oom_count` ;
- pics mesurés par tuile.

Le panneau Réglages & VRAM affiche « budget tuiles / côté choisi ».

### 8.10. Script de calibration

`scripts/calibrate_tile_vram.py` (exécution manuelle, carte au repos) :

- mesure le pic et le temps pour 512 → 1280 px, VAE tuilé et non tuilé ;
- écrit `data/tile_vram_calibration.json` ;
- n'est jamais lancé automatiquement ; sans fichier, le modèle par défaut
  s'applique.

### 8.11. Découpage du code

- `backend/tile_planner.py` (nouveau, **sans torch**) : budget → plan, coût,
  resserrage, replanification. Fonctions pures, testables sur CPU.
- `backend/tiling_selective.py` : calcule `G`, appelle le planificateur,
  exécute, mesure, replanifie.
- `backend/engine.py` / `backend/editing.py` : mesure du budget après
  chargement ; `_auto_hq_tile_side()` reste utilisé par le mode `tiles`
  classique.
- `backend/hardware.py` : modèle de coût par défaut corrigé.

## 9. Géométrie des tuiles classiques

Concerne uniquement `tiling_edit` sans masque (les tuiles VHR relèvent du § 8).

- si `length ≤ tile_side` : une seule tuile `(0, length)` ;
- sinon première tuile `(0, tile_side)`, dernière
  `(length − tile_side, length)`, toutes de taille `tile_side`, chevauchement
  ≥ minimum demandé, positions dédupliquées et triées ;
- interdit : coordonnées négatives, dépassement, tuile GPU > `tile_side`.

## 10. Alpha net aux bords physiques

Après création de `masks.alpha` (VHR) et dans `cropping.paste_back_seamlessly`
(standard) :

1. repérer les pixels sélectionnés sur chaque bord de l'image ;
2. calculer le fondu comme si l'image se prolongeait (miroir) au lieu de noir ;
3. forcer à 255 les pixels sélectionnés du bord ;
4. conserver le fondu normal vers l'intérieur ; angles protégés sur les deux
   axes.

Test de référence : masque collé au bord gauche → alpha 255 au pixel 0
(176 aujourd'hui).

## 11. Fichiers ciblés

| Fichier | Modification |
| --- | --- |
| `backend/tile_planner.py` | **Nouveau** : budget, coût, plan, resserrage, replanification |
| `backend/tiling_selective.py` | Zone `G`, exécution planifiée, OOM par tuile, masque utilisateur autoritatif, alpha aux bords |
| `backend/editing.py` | Mesure du budget après `load_model()` et après la passe globale |
| `backend/engine.py` | Décision VHR unique, transmission du budget, télémétrie |
| `backend/hardware.py` | Modèle de coût par défaut corrigé (terme VAE) |
| `backend/config.py` | `hr_preserve_vhr_on_native`, `hr_tile_vram_margin_mb` |
| `backend/tiling.py` | Ancrage des tuiles classiques, poids pour tuiles de tailles variées |
| `backend/cropping.py` | Alpha net aux bords en mode standard |
| `scripts/calibrate_tile_vram.py` | **Nouveau** : calibration manuelle |
| `frontend/*` | Option VHR forcé, affichage budget/côté, libellé Mode Auto |
| `tests/test_tile_planner.py` | **Nouveau** |
| `tests/test_hq.py`, `tests/test_config.py`, `tests/test_low_vram_resolution.py`, `tests/test_server.py`, `tests/test_frontend_contract.py` | Adaptations |

## 12. Tests

### 12.1. Planificateur (purs, sans GPU)

Avec la table du § 8.2 comme modèle de coût :

| Budget | Attendu |
| ---: | --- |
| 500 Mio | 0 tuile générée, tout en déterministe, rendu complet |
| 700 Mio | 512 px |
| 1 100 Mio | 640 px |
| 1 500 Mio | 768 px |
| 3 000 Mio | 768 ou 1024 px selon le temps estimé, jamais < 768 |

- le resserrage réduit le côté sans changer le nombre de tuiles ;
- toutes les tuiles sont dans l'image, de taille identique par composante ;
- l'union des tuiles couvre 100 % de `G` ;
- aucune tuile ne couvre une zone uniquement floue ;
- graines identiques avant/après replanification pour une même position ;
- OOM simulé à la 3ᵉ tuile : tuiles 1–2 conservées, seul le reste est
  replanifié, aucun pixel de `G` oublié ;
- deux OOM au plancher → bascule déterministe sans exception.

### 12.2. Intégration (pipeline simulé)

- le budget est lu après `load_model()` (ordre des appels vérifié) ;
- un budget faible réduit aussi la passe globale ;
- `hq_tile_side` explicite agit comme plafond ;
- télémétrie `tile_plan` présente et cohérente.

### 12.3. Autres sujets

- masque utilisateur : pas de propositions, pas de callback, frange incluse,
  aucune modification hors sélection étendue ;
- VHR forcé : estimation et exécution annoncent le même mode, dimensions
  conservées, `resize` respecté ;
- géométrie classique : 1501×901, 3072×2048, 3840×2160, 7680×4320, côté
  inférieur à la tuile ;
- bords : quatre bords, deux angles, pipeline identité sans artefact ;
- frontend : contrôles présents, câblés, traduits, sans logique inline.

### 12.4. Validation réelle

Sur `tests/images/ahmetyuksek-woman-10339938.jpg`, avec le prompt de référence,
en simulant des budgets de 1, 2, 4 et 24 Go (`hr_tile_vram_margin_mb`) :

- rendu complet dans tous les cas, sans fantôme ni texte ;
- nombre de tuiles générées et côté conformes au § 12.1 ;
- aucun OOM non rattrapé ; pic mesuré < budget.

## 13. Ordre d'implémentation

1. **Planificateur VRAM** (`tile_planner.py` + tests purs), mesure du budget
   après chargement, exécution planifiée et OOM par tuile.
2. Script de calibration et modèle de coût corrigé.
3. Masque utilisateur autoritatif avec frange.
4. Décision VHR unique et option de conservation.
5. Alpha net aux bords, puis géométrie des tuiles classiques.
6. Frontend (budget/côté, VHR forcé, libellé Auto), traductions.
7. Suite complète, Ruff, validation réelle § 12.4.

## 14. Critères d'acceptation

- aucun rendu VHR n'échoue faute de VRAM tant que `hq_fallback_to_current` est
  actif : la qualité se dégrade (tuiles plus petites, puis restitution sans
  génération) ;
- le pic mesuré de chaque tuile reste sous le budget annoncé ;
- un OOM ne fait jamais recalculer une tuile terminée ;
- un masque utilisateur non vide est toujours autoritatif ;
- le Mode Auto ne produit aucune attente ;
- les pixels sélectionnés au bord de l'image sont opaques ;
- les chemins `standard`, `tiles`, suppression et fallback conservent leurs
  résultats ;
- la suite complète et Ruff passent.

## 15. Commandes de validation

```powershell
.\runtime\python.exe -m pytest -q
.\runtime\python.exe -m ruff check backend tests
.\runtime\python.exe -m pytest -q tests\test_hq.py tests\test_tile_planner.py
```
