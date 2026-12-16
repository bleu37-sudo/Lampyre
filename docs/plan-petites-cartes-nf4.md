# Plan — FIBO 2.0 Edit Turbo plus rapide et plus léger sur petites cartes (GTX 1660 → RTX 3060)

> Complète [plan-acceleration-fibo-6-8go.md](./plan-acceleration-fibo-6-8go.md). Chaque piste ci-dessous a été **vérifiée contre le code** (Lampyre 3.7.11) et contre les dépôts Hugging Face avant d'être retenue. Les pistes non utiles sont listées en §5 avec la raison.

## 1. Constat

| Composant | Format officiel (`briaai/Fibo-2.0-edit-turbo`) | Taille |
|---|---|---|
| `transformer` (`BriaFibo2Transformer2DModel`, 8,1 B) | BF16, 2 shards | 16,25 Go |
| `text_encoder` (Qwen3-VL-4B-Instruct) | BF16 | 8,88 Go |
| `vae` (FLUX.2) | BF16 | 0,34 Go |
| **Total téléchargé** | dépôt complet, sans filtre ([`download_model`](../backend/engine.py#L719)) | **~25,5 Go** |

La taille n'a jamais changé (même `MODEL_ID` depuis la v1.2). Toutes les quantifications actuelles (NF4, INT8 TorchAO, FP8 stockage) sont faites **à la volée au chargement** à partir du BF16 : elles réduisent la VRAM, pas le disque ni le téléchargement, et requantifient ~15 Go à chaque lancement.

## 2. Vérification des pistes

| # | Piste | Verdict | Preuve |
|---|---|---|---|
| V1 | La RTX 3060 12 Go est mal servie | **Confirmé — gain majeur** | `resolve_profile` → `high` au-delà de 9,2 Go ([hardware.py](../backend/hardware.py#L917)). `resolve_small_vram_tuning` renvoie `None` au-delà de 9 200 Mo ([hardware.py](../backend/hardware.py#L188)). Le placement direct n'existe qu'à partir de 23 Go ([engine.py](../backend/engine.py#L1092)), donc la 3060 **streame 15 Go de BF16 à chaque étape** (4 × 15 = 60 Go par retouche). Avec `tuning=None`, le mode d'épinglage vaut `on_the_fly` ([hardware.py](../backend/hardware.py#L235)) : `low_cpu_mem_usage=True` ([engine.py](../backend/engine.py#L1240)), ce qui **ré-épingle chaque groupe à chaque passage** (problème P1 du plan 6-8 Go). Or le chemin « NF4 résident » existe déjà et a été mesuré sur 8 Go (activations 1 024 px ≈ 1 359 Mo, [estimate_dit_activation_mb](../backend/hardware.py#L260)) : 4 150 + 1 359 + 1 300 Mo de marge ≈ 6,8 Go, ce qui tient largement dans 12 Go. |
| V2 | Un pipeline NF4 pré-quantifié compatible diffusers existe | **Confirmé** | `userisnotavailable/Fibo-2.0-edit-turbo-6GB-VRAM`, dossier `nf4/` : transformer 4,20 Go, text_encoder 2,87 Go, VAE 0,34 Go, tokenizer 0,01 Go, **total 7,42 Go**. `config.json` contient un `quantization_config` bitsandbytes (`nf4`, double quant), lu nativement par `from_pretrained`. Le dépôt n'est **pas** verrouillé (`gated: false`), n'a aucun téléchargement et n'a été testé que sous Linux (RTX 3060 Laptop 6 Go : ~46 s par retouche 1 024², pic 5,25 Gio). |
| V3 | Le dtype de calcul NF4 sérialisé convient à toutes les cartes | **Non — à corriger** | Le dépôt fige `bnb_4bit_compute_dtype: "bfloat16"`. Sur Turing et Pascal, le BF16 n'est pas natif (émulé et lent). Lampyre impose aujourd'hui `float16` (GTX 1660) ou `float32` (GTX 1070/1070 Ti) via `nf4_compute_dtype` ([hardware.py](../backend/hardware.py#L86), [quantization.py](../backend/low_vram/quantization.py#L65)). Il faudra **réécrire `compute_dtype` sur chaque `bnb.nn.Linear4bit` après chargement** (attribut public, utilisé par `forward`). |
| V4 | Les dépendances sont prêtes | **Confirmé** | `bitsandbytes>=0.45.0` figure dans [requirements.txt](../requirements.txt). Hors Blackwell, [Lancer_Lampyre.bat](../Lancer_Lampyre.bat) installe torch 2.6.0 cu124 ; les wheels Windows bitsandbytes CUDA 12.4 incluent sm_60, donc NF4 fonctionne sur Pascal. |
| V5 | NF4 est compatible avec le streaming par blocs | **Non (déjà connu)** | `apply_group_offloading` ne gère pas `quant_state` de `Params4bit` (P3 du plan 6-8 Go) ; l'auteur du dépôt NF4 rapporte « illegal memory access ». **Conséquence :** en NF4, le transformer doit être résident, ou déplacé en entier entre deux phases (text encoder → DiT), jamais streamé par blocs. |
| V6 | Pascal : calculer en FP32 au lieu de FP16 accélère | **Non retenu (non démontré)** | Le « FP16 = 1/64 » ne concerne que les FMA FP16 natives. PyTorch exécute les GEMM FP16 via `cublasGemmEx` en `CUBLAS_COMPUTE_32F` (accumulation FP32, cf. [forum PyTorch](https://discuss.pytorch.org/t/torch-matmul-launch-different-cuda-kernel-from-cublas/205785)), et les kernels élémentaires calculent en `opmath` FP32. Le FP16 de stockage ne subit donc probablement pas la pénalité, tout en divisant la mémoire par 2. Le passage au FP32 pourrait être **plus lent**, faute de place. À mesurer seulement (§6.2). |
| V7 | Ajouter une option « Rapide » 2–3 étapes | **Inutile** | Déjà présente : champ `optSteps` de 2 à 12, défaut 4 ([index.html](../frontend/index.html#L655)). Le LoRA `akhaliq/Fibo-2.0-edit-IDM-2steps` n'a pas d'évaluation finalisée et le 1 étape est nettement moins bon : non retenu. |
| V8 | Conseiller de désactiver le « Sysmem Fallback » NVIDIA | **Déjà couvert** | [`_configure_vram_fraction`](../backend/engine.py#L760) plafonne déjà l'allocateur dans la VRAM dédiée pour éviter le débordement WDDM. Une simple note dans le README suffit. |
| V9 | Les fichiers INT8 ConvRot / GGUF (ComfyUI) sont réutilisables | **Non** | Mise en page différente (qkv fusionnés, w13 rembourré), et `BriaFibo2Transformer2DModel` n'a pas de chargement `from_single_file`/GGUF dans diffusers. Il faudrait écrire un convertisseur et un noyau ConvRot. |

## 3. Plan retenu

### Phase 1 — Profil 12 Go (RTX 3060, 3080 12 Go, 4070) : NF4 résident *(gain le plus élevé, faible risque)*

Aucun nouveau téléchargement : on réutilise la quantification NF4 à la volée qui existe déjà.

1. [`resolve_profile`](../backend/hardware.py#L917) : ajouter un profil `12gb` pour 9,2 Go < VRAM ≤ 12,5 Go (sinon `high`). Accepter `12gb` dans `vram_profile`.
2. [`resolve_small_vram_tuning`](../backend/hardware.py#L173) : relever la borne à 12 800 Mo et accepter `12gb`. Avec `bitsandbytes`, format `nf4` et placement `resident` ; sans lui, `int8_wo`, sinon `fp8_storage` en `stream`. `text_encoder_image_size=768`, `qwen_resident_vram_mb≈6000`.
3. [`resolve_transformer_weight_format`](../backend/hardware.py#L142) : traiter `12gb` comme `8gb`, c'est-à-dire NF4 en priorité.
4. [`resolve_max_edit_side`](../backend/hardware.py#L932) : 1 024 pour `12gb`.
5. [`select_cuda_dtype`](../backend/hardware.py#L948) : inchangé (BF16 sur Ampere et plus récent).
6. VAE résident (déjà le cas hors `6gb`).
7. Partout où `profile in ("6gb", "8gb")` est testé (engine, low_vram, frontend), vérifier s'il faut inclure `12gb`.

**Attendu :** 0 octet de transformer transféré par étape (contre 15 Go aujourd'hui), plus de ré-épinglage. Gain estimé de ×2 à ×4 sur le débruitage, à mesurer (§6.2).

### Phase 2 — Cache NF4 local *(chargements plus rapides, disque divisé par ~3 après la 1ʳᵉ fois)*

Source officielle conservée (licence et gating Bria respectés).

1. Après le premier chargement NF4 réussi : `pipe.transformer.save_pretrained(<DATA_DIR>/models/Fibo-2.0-edit-turbo-nf4/transformer)`, plus quantification et sauvegarde du `text_encoder` en NF4. bitsandbytes ≥ 0.41.3 sérialise le 4 bits.
2. Aux lancements suivants : charger depuis le cache. On supprime ainsi ~15 Go de lecture disque et la requantification à chaque démarrage.
3. Option UI « Libérer l'espace BF16 (~25 Go) » : supprime le dossier BF16 une fois le cache validé, en avertissant que repasser en format natif impose un nouveau téléchargement.
4. Invalider le cache si la version de bitsandbytes, de diffusers ou le `sha` du modèle change (stocker un `lampyre_nf4.json`).

### Phase 3 — Téléchargement allégé NF4 (~7,4 Go) *(répond directement aux 25 Go ; opt-in)*

1. Nouveau réglage `model_variant` : `official_bf16` (défaut) ou `community_nf4`. Pour `community_nf4` :
   - `snapshot_download(repo_id="userisnotavailable/Fibo-2.0-edit-turbo-6GB-VRAM", allow_patterns=["nf4/*"], revision=<sha figé>)` ;
   - figer la révision : `84cda8e64f5b190f10d22f4f7be663cd43074eb1` à la date du plan ;
   - vérifier les tailles et SHA256 attendus.
2. `is_model_downloaded` / `MODELS_DIR` dépendent de la variante. `_ensure_valid_model_index` ne doit pas réécrire l'index du dossier NF4.
3. Au chargement d'une variante pré-quantifiée :
   - ne pas passer de `quantization_config` (déjà dans `config.json`) ;
   - réécrire `compute_dtype` de tous les `Linear4bit` du transformer et du text encoder selon la carte : `nf4_compute_dtype` du `LegacyGTXSpec`, sinon le `dtype` retenu par `select_cuda_dtype` (V3).
4. Placement selon le profil (V5) :
   - **`12gb`** : text encoder NF4 (2,9 Go) et transformer NF4 (4,2 Go) résidents en même temps, VAE résident.
   - **`8gb`** : transformer résident ; text encoder NF4 sur CUDA pendant l'encodage, puis renvoyé sur CPU (`.to("cpu")`, supporté par bitsandbytes 4 bits). On transfère 2,9 Go par retouche au lieu de streamer 8,3 Go de BF16.
   - **`6gb`** : chaque modèle passe sur CUDA à son tour, en entier (équivalent de `enable_model_cpu_offload`) : text encoder, puis transformer, puis VAE tuilé. Taille d'édition ≤ 768 px. On remplace le repli `fp8_storage` actuel quand la variante NF4 est présente.
5. UI : afficher la licence CC BY-NC 4.0, le statut « dépôt communautaire non vérifié par Bria » et la taille de chaque variante. Proposer la variante par défaut si la VRAM ≤ 12,5 Go, sans l'imposer.

### Phase 4 — Validation matérielle *(obligatoire avant de changer les défauts)*

Voir §6.2. Les défauts des phases 1 et 3 ne passent en `auto` qu'après au moins une mesure sur une 3060 12 Go, une carte 8 Go et une carte 6 Go.

## 4. Configuration cible par carte

| Carte | Profil | Transformer | Text encoder | Calcul | Placement | Taille d'édition |
|---|---|---|---|---|---|---|
| GTX 1660 / Super / Ti | `6gb` (spec `gtx_1660`) | NF4 | NF4 | FP16 (spec actuelle) | Déplacement entier par phase | ≤ 768 px |
| RTX 2060 6 Go | `6gb` | NF4 | NF4 | FP16 | Déplacement entier par phase | ≤ 768 px |
| GTX 1070 / 1070 Ti | `8gb` (spec Pascal) | NF4 (calcul FP32, spec actuelle) | NF4 | FP16 stockage, sauf résultat contraire de §6.2 | Transformer résident, text encoder déplacé | ≤ 1 024 px |
| RTX 3050 / 3060 Ti / 4060 8 Go | `8gb` | NF4 | NF4 | BF16 | Transformer résident, text encoder déplacé | ≤ 1 024 px |
| **RTX 3060 / 3080 / 4070 12 Go** | **`12gb` (nouveau)** | NF4 (ou INT8 si qualité prioritaire, voir §7) | NF4 | BF16 | **Tout résident** | 1 024 px |
| ≥ 16 Go | `high` | inchangé | inchangé | inchangé | inchangé | inchangé |

## 5. Pistes écartées

- **Calcul FP32 généralisé sur Pascal** : bénéfice non démontré (V6), double la mémoire.
- **LoRA IDM 1 ou 2 étapes** : qualité non validée ; le réglage d'étapes existe déjà (V7).
- **INT8 ConvRot, GGUF, NVFP4, OrbitQuant, Nunchaku** : format ComfyUI, Linux, ou RTX 30 et plus récentes, ou aucune version Fibo disponible (V9).
- **`torch.compile`, SageAttention, FlashAttention** : indisponibles ou instables sur Pascal et GTX 16xx sous Windows (rappel du plan 6-8 Go §1.4).
- **Text encoder plus petit** : impossible, le perceiver est entraîné sur les couches et la largeur de Qwen3-VL-4B.

## 6. Tests

### 6.1. Tests unitaires (sans GPU) — à ajouter dans [tests/test_small_vram_tuning.py](../tests/test_small_vram_tuning.py) (existant)

- `resolve_profile` : 12 288 Mo → `12gb` ; 9 000 → `8gb` ; 16 384 → `high`.
- `resolve_small_vram_tuning(profile="12gb", total_vram_mb=12288, bnb_available=True)` → `nf4` et `resident` ; sans bitsandbytes → `int8_wo` ou `fp8_storage` en `stream`.
- Phase 3 : la résolution du dossier et du `repo_id` selon `model_variant` ; `snapshot_download` est appelé avec `allow_patterns=["nf4/*"]` et la révision figée (mock).
- Phase 3 : la réécriture de `compute_dtype` donne `float16` (GTX 1660), `float32` (Pascal) ou `bfloat16` (Ampere), avec de faux modules `Linear4bit`.
- Phase 2 : le cache est invalidé quand la version de bitsandbytes ou le `sha` du modèle change.

Commandes : `.\runtime\python.exe -m pytest -q` puis `.\runtime\python.exe -m ruff check backend tests`.

### 6.2. Validation matérielle (A/B, logs `[MATÉRIEL]` et chronométrage existants)

| Mesure | Avant | Après | Cartes |
|---|---|---|---|
| Durée de débruitage (4 étapes, 1 024 px, 1 référence) | profil `high` en streaming | `12gb` NF4 résident | RTX 3060 12 Go |
| Durée totale de retouche, pic VRAM, RAM | `fp8_storage` en streaming | NF4 pré-quantifié | 6 Go et 8 Go |
| Temps de chargement à froid | BF16 + quantification à la volée | cache NF4 (phase 2) | toutes |
| Qualité : 10 retouches de référence, SSIM et inspection visuelle | BF16 | NF4 | une carte |
| Micro-benchmark Pascal : matmul 4 096², FP16 contre FP32 | — | — | GTX 1070 Ti (décide V6) |

## 7. Risques

| Risque | Mitigation |
|---|---|
| Licence : dépôt communautaire **non verrouillé** qui redistribue des poids CC BY-NC 4.0 normalement soumis à acceptation | Phase 3 en opt-in, licence affichée, phase 2 (source officielle) recommandée par défaut |
| Dépôt communautaire modifié ou supprimé | Révision figée et vérification SHA256 ; repli automatique sur la variante officielle |
| Qualité NF4 inférieure au BF16 | Validation §6.2 ; sur 12 Go, variante INT8 TorchAO à évaluer (7,6 Go), ce qui demande de lever la restriction « résident = NF4 uniquement » dans [`resolve_transformer_placement`](../backend/hardware.py#L324) |
| `compute_dtype` BF16 sérialisé utilisé sur Turing ou Pascal | Réécriture systématique après chargement (V3), avec un test dédié |
| NF4 combiné par erreur au streaming par blocs | Garde-fou existant (`RuntimeError` si `tuning is None`) à étendre à la variante pré-quantifiée |
| bitsandbytes absent ou noyau incompatible | Repli `int8_wo`, puis `fp8_storage` (déjà en place) ; variante NF4 grisée dans l'UI |

## 8. Fichiers impactés

- [backend/hardware.py](../backend/hardware.py) : profil `12gb`, tuning, format, taille d'édition.
- [backend/engine.py](../backend/engine.py) : variante de modèle, téléchargement filtré, cache NF4, réécriture `compute_dtype`, placement du text encoder NF4.
- [backend/low_vram/quantization.py](../backend/low_vram/quantization.py) : quantification NF4 du text encoder, helper `set_bnb_compute_dtype`.
- [backend/config.py](../backend/config.py) : réglages `model_variant`, `vram_profile=12gb`.
- [frontend/index.html](../frontend/index.html), `settings.js`, `i18n.js` : choix de variante, licence, profil 12 Go.
- [README.md](../README.md) : espace disque par variante, note sur le Sysmem Fallback.
- [tests/test_small_vram_tuning.py](../tests/test_small_vram_tuning.py) : tests §6.1.
