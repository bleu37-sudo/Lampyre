# Plan d'accélération — FIBO 2.0 Edit Turbo sur GPU 6 Go et 8 Go

> Statut : **implémentation logicielle effectuée ; validation matérielle 6/8 Go restante**. Ce plan complète [plan-optimisation-gtx-1660-1070ti.md](./plan-optimisation-gtx-1660-1070ti.md) et l'étend à **toutes** les cartes NVIDIA 6–8 Go (GTX 1660, GTX 1070/1070 Ti, RTX 2060, 3050, 3060 Ti, 3070, 4060, 4060 Ti 8 Go, etc.).
>
> Implémenté dans le code : profil `SmallVRAMTuning`, réglages UI, télémétrie PCIe, cache/pinning généralisés, stockage FP8, chargement TorchAO INT8, chargement NF4 transformer seul, garde-fou contre le streaming bitsandbytes, placement résident budgété et chronométrage des phases. Le benchmark A/B et le spike qualité B0 n'ont pas été exécutés : la machine de validation disponible est une RTX 5090 32 Go.

---

## 1. Diagnostic

### 1.1. Tailles réelles du modèle (mesurées dans `data/models/Fibo-2.0-edit-turbo`)

| Composant | Classe | Taille disque (BF16) | Paramètres ≈ | Exécutions par retouche |
|---|---|---|---|---|
| `transformer` | `BriaFibo2Transformer2DModel` (44 blocs, `dim=3584`, 28 têtes) | **15,14 Go** | ~7,6 B | **1 × par étape** (`steps=4` par défaut) |
| `text_encoder` | `Qwen3VLForConditionalGeneration` (36 couches) | **8,27 Go** | ~4,1 B | 1 × par retouche (et par tuile) |
| `vae` | FLUX.2 VAE | 0,31 Go (0,62 Go en FP32) | — | 1 encode + 1 decode |

Le goulot n'est **pas** le calcul mais le **transfert PCIe** : le transformer ne tient pas en VRAM et repasse intégralement par le bus à chaque étape de débruitage.

### 1.2. Coût théorique du transfert par retouche (4 étapes)

PCIe 3.0 x16 ≈ 11 Go/s effectifs, PCIe 3.0 x8 ≈ 5,5 Go/s. **Attention :** RTX 3050, 4060 et 4060 Ti sont câblées en **x8** ; sur une carte mère PCIe 3.0, leur débit est divisé par 2.

| Format des poids du transformer | Octets transférés / retouche | x16 | x8 |
|---|---|---|---|
| BF16/FP16 en streaming (actuel) | 4 × 15,14 = **60,6 Go** | ~5,5 s | ~11 s |
| FP8 stockage / INT8 weight-only en streaming | 4 × 7,6 = **30,3 Go** | ~2,8 s | ~5,5 s |
| NF4 en streaming | 4 × ~4,2 = **~17 Go** | ~1,5 s | ~3,1 s |
| NF4 **résident** en VRAM (8 Go) | ~4,2 Go une seule fois (0 si déjà résident) | ≤ 0,4 s | ≤ 0,8 s |
| Text encoder BF16 (par couche, async) | 8,27 Go | ~0,75 s | ~1,5 s |

Ces chiffres sont des **minimums** : ils n'incluent ni la latence de synchronisation entre blocs, ni le surcoût d'épinglage décrit ci-dessous.

### 1.3. Problèmes identifiés dans le code actuel

| # | Problème | Emplacement | Impact |
|---|---|---|---|
| P1 | Transformer chargé avec `apply_group_offloading(..., use_stream=True, low_cpu_mem_usage=True)`. Dans diffusers 0.43, `low_cpu_mem_usage=True` **ré-épingle chaque groupe à chaque passage** (`_pinned_memory_tensors()` → `tensor.pin_memory()` sur tout le groupe, cf. `diffusers/hooks/group_offloading.py:199-206`). La doc diffusers indique que cela « peut annuler les bénéfices des streams ». | `backend/engine.py:846-856` (chemin standard), `backend/low_vram/manager.py:257-268` et `:312-323` (chemin Low-VRAM) | Copie RAM→RAM épinglée de 15 Go à **chaque étape** + `cudaHostAlloc` coûteux sous Windows |
| P2 | Quantification NF4 = **code mort** : `bitsandbytes` absent de `requirements.txt` et du runtime ; `resolve_gpu_quantization_mode()` ne renvoie `bnb_nf4` en mode `auto` que si `legacy_spec` est actif ; l'option `bnb_nf4` n'existe pas dans l'UI. | `requirements.txt`, `backend/low_vram/quantization.py:32-34`, `frontend/index.html:572-576` | Gain ×2–×3 jamais obtenu |
| P3 | NF4 (bitsandbytes) **incompatible** avec `apply_group_offloading` : le hook fait `tensor.data = source.to(device)` ; pour un `Params4bit`, `quant_state` (absmax, code) reste sur l'ancien device. diffusers 0.43 ne traite spécialement que les tenseurs **torchao** (`_is_torchao_tensor`, `_swap_torchao_tensor`). | `diffusers/hooks/group_offloading.py:208-218` | NF4 + streaming par blocs = sorties corrompues / erreurs device |
| P4 | Toutes les optimisations « petites cartes » sont **gatées sur 2 noms de GPU** (`detect_legacy_gtx_tier`) : cache `prompt_embeds`, épinglage Qwen3-VL, prefetch async Qwen, résidence temporaire Qwen. Une RTX 3060 Ti 8 Go ou une RTX 2060 6 Go n'en bénéficie pas. | `backend/hardware.py:92-117`, `backend/engine.py:806-817`, `:1462-1467`, `:2005-2012`, `:2218-2225`, `backend/low_vram/manager.py:221` | -4 à -6 s par variante perdues, encodage Qwen plus lent |
| P5 | Aucune visibilité sur le lien PCIe (génération / largeur) ni sur le temps passé en transfert vs calcul. | logs `[MATÉRIEL]` dans `backend/engine.py:1076` | Impossible de diagnostiquer une carte x8 sur PCIe 3.0 |

### 1.4. Pistes écartées (rappel, cf. plan GTX §3.2)

- `torch.compile` / Triton : recompilations avec l'offload par blocs sous Windows, Triton non supporté sur Pascal.
- FlashAttention-2 / calcul FP8 natif : nécessitent SM 8.0 / SM 8.9 ; ne réduisent pas le transfert PCIe, qui est le vrai goulot.
- `expandable_segments` : non supporté sous Windows.
- Réduire `steps` sous 4 : modèle Turbo distillé pour 4 étapes, perte de qualité.

---

## 2. Objectifs et critères d'acceptation

| Carte cible | Référence actuelle | Objectif |
|---|---|---|
| 8 Go (RTX 3060 Ti / 3070 / 4060 / 1070 Ti), crop 768 px, 4 étapes | T₀ mesuré en phase 0 | **≤ 0,5 × T₀** (phases A+B), **≤ 0,35 × T₀** avec placement résident (phase C) |
| 6 Go (RTX 2060 / GTX 1660), crop 768 px, 4 étapes | T₀ mesuré en phase 0 | **≤ 0,6 × T₀** |
| Cartes ≥ 12 Go / CPU | — | **Aucun changement de comportement** |

Contraintes :
- Pas de régression de qualité visible : comparaison visuelle sur un jeu de 10 retouches de référence (même seed), et écart moyen par pixel inférieur à un seuil à fixer en phase 0 pour les formats FP8/INT8.
- Aucun OOM ni débordement WDDM vers la RAM partagée (`[VRAM]` reste sous le plafond `_configure_vram_fraction`).
- Pic RAM système compatible avec une machine **16 Go** (dégradation propre, pas de crash).
- Chaque optimisation désactivable par réglage pour benchmark A/B.

---

## 3. Architecture cible

### 3.1. Nouveau gating : `SmallVRAMTuning`

Remplacer le gating « nom de GPU » par un gating **capacitaire**, en conservant `LegacyGTXSpec` pour ce qui est réellement spécifique à l'architecture (SDPA, accumulation FP32 Pascal, INT8 interdit sur SM 6.1).

Dans `backend/hardware.py`, ajouter :

```python
@dataclass(frozen=True)
class SmallVRAMTuning:
    active: bool                      # profil 6gb/8gb détecté ET réglage != "off"
    profile: str                      # "6gb" | "8gb"
    enable_prompt_cache: bool         # cache prompt_embeds (multi-variantes)
    pin_text_encoder: bool            # PinBudget pour Qwen3-VL
    qwen_async_prefetch: bool         # QwenLayerStreamer avec prefetch
    qwen_resident_vram_mb: float      # résidence temporaire Qwen (aide prompt)
    transformer_pin_mode: str         # "prepin" | "partial" | "on_the_fly"
    transformer_weight_format: str    # "native" | "fp8_storage" | "int8_wo" | "nf4"
    transformer_placement: str        # "stream" | "resident"
    text_encoder_image_size: int      # 768 (8 Go) / 512 (6 Go) par défaut

def resolve_small_vram_tuning(
    settings: dict, *, device: str, profile: str, total_vram_mb: float,
    free_vram_mb: float, ram_available_mb: float, legacy_spec: LegacyGTXSpec | None,
    bf16_supported: bool, available_backends: set[str],
) -> SmallVRAMTuning | None:
    ...
```

Règles :
1. `device != "cuda"` → `None`.
2. `profile not in ("6gb", "8gb")` → `None` (les cartes ≥ 12 Go gardent le chemin actuel).
3. `settings["small_vram_optimizations"] == "off"` → `None`.
4. Si `legacy_spec` est actif, ses valeurs **priment** (`text_encoder_image_size`, `qwen_resident_vram_mb`, `supported_gpu_quantization`, `nf4_compute_dtype`).
5. `transformer_weight_format` résolu par §5 (chaîne de repli), `transformer_pin_mode` par §4.1, `transformer_placement` par §6.

Valeurs par défaut hors legacy :

| Champ | 6 Go | 8 Go |
|---|---|---|
| `enable_prompt_cache` | `True` | `True` |
| `pin_text_encoder` | `True` | `True` |
| `qwen_async_prefetch` | `True` | `True` |
| `qwen_resident_vram_mb` | `3000` | `5000` |
| `text_encoder_image_size` | `512` | `768` (inchangé) |

### 3.2. Nouveaux réglages (`backend/config.py`, `backend/low_vram/config.py`)

| Clé | Valeurs | Défaut | Rôle |
|---|---|---|---|
| `small_vram_optimizations` | `"auto"`, `"off"` | `"auto"` | Interrupteur global A/B (calqué sur `legacy_gtx_optimizations`, normalisé dans `backend/config.py:133-137`) |
| `transformer_weight_format` | `"auto"`, `"native"`, `"fp8_storage"`, `"int8_wo"`, `"nf4"` | `"auto"` | Format des poids du transformer |
| `transformer_pinning` | `"auto"`, `"prepin"`, `"partial"`, `"off"` | `"auto"` | Stratégie d'épinglage RAM du transformer |
| `transformer_placement` | `"auto"`, `"stream"`, `"resident"` | `"auto"` | Placement du transformer |

- Les inclure dans `low_vram_signature` (`backend/engine.py:1053-1062`) pour forcer un rechargement quand ils changent.
- Garder `transformer_quantization` / `quantization_mode` pour compatibilité ; mapper `bnb_nf4` → `transformer_weight_format="nf4"`.

### 3.3. Télémétrie

Exposer dans `get_vram_and_model_info()` (`backend/engine.py:264-267`) : `small_vram_tuning` (dict), `transformer_weight_format_applied`, `transformer_pin_mode_applied`, `transformer_placement_applied`, `pcie_link` (`gen`, `width`, `max_gen`, `max_width`).

---

## 4. Phase A — Gains sans risque qualité

### A1. Épinglage persistant du transformer (corrige P1)

**Fichiers** : `backend/engine.py` (`_apply_memory_optimizations`), `backend/low_vram/manager.py`, `backend/low_vram/streaming.py`, `backend/low_vram/pinning.py`.

1. Calculer `transformer_bytes = sum(p.numel() * p.element_size() for p in transformer.parameters())` **après** application du format de poids (§5), car l'épinglage doit porter sur la taille finale.
2. Calculer `budget = resolve_pinning_budget(ram_available_mb, settings)` (40 % de la RAM libre sous Windows), en retirant la part déjà réservée à Qwen3-VL (`PinBudget(budget // 2)` actuel → réserver plutôt `min(budget // 2, qwen_bytes)`).
3. Résolution de `transformer_pin_mode` :
   - `transformer_bytes <= budget_restant` → **`prepin`** : `apply_group_offloading(..., use_stream=True, low_cpu_mem_usage=False, record_stream=False)`. diffusers épingle une seule fois dans `_init_cpu_param_dict()`.
   - sinon, si `settings["transformer_pinning"] != "off"` → **`partial`** : utiliser le `CudaBlockStreamer` existant (`backend/low_vram/streaming.py:88`), qui épingle de façon persistante bloc par bloc jusqu'au budget (`pin_budget_bytes`, lignes 245-263), le reste restant en mémoire pageable. Il faut l'activer hors mode Low-VRAM : extraire de `LowVRAMManager.apply_load_strategy()` la logique d'installation (résidence des sous-modules `noise_refiner`, `perceiver`, `final_layer`, buffers) dans une fonction réutilisable `install_transformer_block_streamer(pipe, torch, pin_budget_bytes, prefetch_blocks, cancel_check)`.
   - sinon → `on_the_fly` (comportement actuel).
4. Envelopper l'épinglage dans `try/except (RuntimeError, MemoryError)` → repli `on_the_fly` + log `[GPU] Épinglage transformer impossible (...)`.
5. Log : `[GPU 8GB] Transformer épinglé : 7 580 Mo (prepin) / budget 9 800 Mo.`

**Note** : en BF16 (15,1 Go), `prepin` exige ~38 Go de RAM libre, donc il sera rare. A1 donne tout son effet **combiné au §5** (FP8/INT8 : 7,6 Go ; NF4 : ~4,2 Go).

**Gain attendu** : -20 à -40 % sur la phase de débruitage, à mesurer.

### A2. Généraliser les optimisations « petites cartes » (corrige P4)

**Fichiers** : `backend/engine.py`, `backend/low_vram/manager.py`.

Remplacer les conditions `legacy_spec is not None` suivantes par `self._small_vram_tuning is not None` (attribut ajouté, réinitialisé dans `unload_model()` à `backend/engine.py:577-578`) :

| Emplacement | Optimisation | Condition actuelle | Nouvelle condition |
|---|---|---|---|
| `engine.py:806-817` | `PinBudget` + `enable_async_prefetch` Qwen3-VL | `legacy_spec` | `tuning.pin_text_encoder` / `tuning.qwen_async_prefetch` |
| `engine.py:1462-1467` | Cache LRU `prompt_embeds` | `self._active_legacy_spec is None` → return | `not tuning.enable_prompt_cache` → return |
| `engine.py:177-184` | Plafond `text_encoder_image_size` | `legacy_spec.text_encoder_image_size` | `tuning.text_encoder_image_size` |
| `engine.py:2005-2012`, `:2218-2225` | `temporary_vram_residency` Qwen (aide prompt) | `legacy_spec.qwen_resident_vram_mb` | `tuning.qwen_resident_vram_mb` |
| `low_vram/manager.py:221` | Offload Qwen par couche en Low-VRAM | `self.legacy_spec` | `self.tuning` |

**Ne pas généraliser** `legacy_cuda_math_context` (SDPA / accumulation FP32) : c'est spécifique à Pascal et à Turing sans Tensor Cores. Sur RTX, le SDPA par défaut (Flash/mem-efficient) est déjà optimal.

**Gain attendu** : encodage Qwen3-VL plus rapide (pinning + prefetch) ; -4 à -6 s par variante multi-seed.

### A3. Diagnostic PCIe et chronométrage (corrige P5)

**Fichiers** : `backend/hardware.py`, `backend/engine.py`, `backend/low_vram/profiler.py`.

1. `hardware.query_pcie_link()` : `nvidia-smi --query-gpu=pcie.link.gen.current,pcie.link.width.current,pcie.link.gen.max,pcie.link.width.max --format=csv,noheader,nounits` (via `subprocess`, timeout 3 s, déjà utilisé dans `hardware.py`). La lecture doit se faire **pendant** une charge : au repos, le GPU descend en Gen 1 (constaté : `pcie.link.gen.current=1` sur la machine de dev).
2. Log au chargement : `[PCIe] Gen 3 x8 (max Gen 4 x8) → débit effectif estimé ~5,5 Go/s`.
3. Avertissement si `width < 16` et `gen <= 3` : `[PCIe] Lien limité : le format FP8/NF4 est fortement recommandé.`
4. Chronométrer et logger par retouche : `encode_prompt` (Qwen3-VL), `denoise` (total + par étape via `callback_on_step_end`, déjà branché à `engine.py:1598-1607`), `vae_decode`. Réutiliser `LowVRAMProfiler.snapshot()` si le manager est actif.

---

## 5. Phase B — Réduire les octets transférés (format des poids du transformer)

Chaîne de résolution de `transformer_weight_format="auto"` sur une carte 6/8 Go :

```
nf4      si bitsandbytes disponible ET placement résident possible (§6) ET validé (spike B0)
int8_wo  si torchao disponible ET validé (spike B0)
fp8_storage  sinon (aucune dépendance supplémentaire)
native   si tout échoue (comportement actuel)
```

Sur les cartes ≥ 12 Go, `auto` → `native` (inchangé).

### B0. Spike de validation (obligatoire avant d'activer par défaut)

Script hors app `tools/bench_fibo_formats.py` (non livré) exécutant, pour chaque format × {GTX 1660 6 Go, RTX 2060 6 Go, RTX 3060 Ti/4060 8 Go, GTX 1070 Ti 8 Go} :
- chargement OK / pic RAM / pic VRAM ;
- temps `encode_prompt` / `denoise` / `decode` sur 3 crops (512, 768, 1024) ;
- 10 retouches de référence à seed fixe → PSNR/SSIM vs `native` + revue visuelle ;
- vérification d'absence de NaN / image noire (FP16 sur Pascal).

Résultat attendu : une matrice « format autorisé par architecture » codée en dur dans `SmallVRAMTuning`.

### B1. `fp8_storage` — layerwise casting diffusers (aucune dépendance)

**Principe** : les poids sont stockés en `torch.float8_e4m3fn` (1 octet) et convertis à la volée dans le dtype de calcul juste avant chaque couche. Cela fonctionne sur **toutes** les architectures CUDA (simple conversion élément par élément, pas de calcul FP8), d'où une taille et un transfert **divisés par 2**.

**Fichiers** : `backend/engine.py` (`_apply_memory_optimizations`, `load_model`), `backend/low_vram/manager.py`.

1. Après `_load_pipeline_with_fallback()` et **avant** tout hook d'offload :
   ```python
   compute_dtype = self.loaded_dtype  # fp16 (6gb / Pascal / Turing) ou bf16 (Ampere+)
   self.pipe.transformer.enable_layerwise_casting(
       storage_dtype=torch.float8_e4m3fn,
       compute_dtype=compute_dtype,
       non_blocking=True,
   )
   ```
   - Les motifs exclus par défaut (`DEFAULT_SKIP_MODULES_PATTERN` : embeddings, normes, `proj_in/out`) et `_skip_layerwise_casting_patterns = ["t_embedder"]` du modèle (`transformer_bria_fibo2.py:434`) restent dans le dtype de calcul. Envisager d'ajouter `perceiver`, `noise_refiner` et `final_layer` aux exclusions si B0 montre une dégradation.
2. **Ordre des hooks** : layerwise casting **puis** `apply_group_offloading` (la conversion s'exécute après le transfert du groupe sur CUDA, donc ce sont bien 7,6 Go qui transitent). À vérifier par un test qui mesure `param.dtype` et `param.device` dans un `forward_pre_hook` du bloc 0.
3. **Compatibilité `CudaBlockStreamer`** (A1 mode `partial`) : le streamer fait `parameter.data = ...` ; le hook de casting change `param.data` en compute dtype en pré-forward puis en stockage en post-forward. Il faut vérifier que l'ordre streamer → casting → forward → casting → streamer ne laisse pas de copie en compute dtype sur CUDA. Sinon, utiliser uniquement `apply_group_offloading` en `prepin` (7,6 Go épinglés tiennent dans le budget à partir de ~19 Go de RAM libre).
4. **RAM au chargement** : la conversion BF16 → FP8 se fait en RAM, avec un pic d'environ 15,1 + 7,6 Go si elle n'est pas faite en place. La faire **bloc par bloc** (`for block in transformer.transformer_blocks: apply_layerwise_casting(block, ...)` suivi de `gc.collect()`) pour libérer le BF16 au fur et à mesure.
5. **Optionnel (accélère les chargements suivants)** : sauvegarder le transformer FP8 dans `data/models/Fibo-2.0-edit-turbo/.lampyre_cache/transformer_fp8/` (safetensors, 7,6 Go) avec un hash de la révision source ; le recharger directement s'il est présent.
6. Repli : toute exception lors de l'activation entraîne un rechargement en `native` et un log `[FORMAT] FP8 stockage indisponible (...)`.

**Gain attendu** : ~-45 % sur le débruitage en streaming ; avec A1 `prepin`, ~-55 %.

### B2. `int8_wo` — torchao int8 weight-only (alternative de meilleure qualité)

**Principe** : quantification INT8 par canal (avec facteur d'échelle par canal), donc meilleure fidélité que le FP8 sans échelle, pour la même taille (7,6 Go). Point clé : **diffusers 0.43 gère explicitement les tenseurs torchao dans le group offloading** (`_is_torchao_tensor` / `_swap_torchao_tensor`, `group_offloading.py:208-218`), contrairement à bitsandbytes.

1. Dépendance optionnelle : `torchao` (vérifier la disponibilité d'une wheel Windows compatible torch 2.7.x / cu128 ; int8 weight-only n'exige pas de noyau CUDA custom).
2. Chargement : `PipelineQuantizationConfig(quant_mapping={"transformer": TorchAoConfig("int8wo")})` via le paramètre `quantization_config` déjà géré par `_call_from_pretrained_with_kwargs()` (`backend/engine.py:946-974`).
3. Le chargement quantifié se fait sur CPU (pas de VRAM consommée au chargement), puis `apply_group_offloading` + A1 comme pour B1.
4. À activer uniquement si B0 confirme : chargement OK sous Windows, vitesse ≥ FP8 et qualité ≥ FP8.

### B3. `nf4` — bitsandbytes (corrige P2 et P3)

**Principe** : 4 bits par poids, donc ~4,2 Go pour le transformer. C'est le seul format qui permet de garder le transformer **résident** sur une carte 8 Go (§6).

**Fichiers** : `requirements.txt`, `backend/low_vram/quantization.py`, `backend/low_vram/config.py`, `backend/engine.py`, `frontend/index.html`, `frontend/settings.js`, `frontend/i18n.js`.

1. **Dépendance** : ajouter `bitsandbytes>=0.45.0; sys_platform == "win32" or sys_platform == "linux"` à `requirements.txt`. Vérifier en B0 le support SM 6.1 (Pascal) et SM 7.5 de la version retenue avec CUDA 12.8.
2. **`resolve_gpu_quantization_mode()`** (`quantization.py:18-45`) : en `auto`, renvoyer `bnb_nf4` si `tuning is not None and tuning.transformer_weight_format == "nf4"`, et non plus seulement si `legacy_spec` est actif. Conserver le refus de `bnb_int8` sur SM 6.1.
3. **Quantifier uniquement le transformer** : retirer `text_encoder` du `quant_mapping` (`quantization.py:84-97`) par défaut. Raisons : Qwen3-VL est sensible à la quantification (vision + langage) ; son streaming par couche (`QwenLayerStreamer`) suppose des `nn.Parameter` standards ; et le chemin actuel laisse un text encoder bnb non géré (`te_bnb_quantized` → aucun offload, `engine.py:800-804`), ce qui risque un OOM sur 6 Go. Exposer `text_encoder_quantization` (`"none"` par défaut) pour les tests.
4. **Ne jamais appliquer `apply_group_offloading` ni `CudaBlockStreamer` à un transformer bnb** (P3). Dans `_apply_memory_optimizations()` :
   ```python
   transformer_is_bnb = bool(getattr(transformer, "is_loaded_in_4bit", False) or getattr(transformer, "is_loaded_in_8bit", False))
   if transformer_is_bnb:
       placement = resolve_transformer_placement(...)  # §6
       if placement == "resident":
           ...  # déjà sur CUDA après chargement bnb ; ne rien faire
       else:
           raise UnsupportedPlacement  # → repli fp8_storage (rechargement)
   ```
   Le même garde-fou est nécessaire dans `LowVRAMManager.apply_load_strategy()` (`manager.py:302-323`, branche `elif transformer is not None`).
5. **Chargement sur GPU** : bitsandbytes quantifie au moment du placement sur CUDA, donc le transformer NF4 arrive directement en VRAM (~4,2 Go). Pour éviter le pic : charger le pipeline **sans** transformer (`transformer=None`), installer les offloads de `text_encoder` et `vae`, `flush_vram()`, puis charger `BriaFibo2Transformer2DModel.from_pretrained(..., subfolder="transformer", quantization_config=bnb_cfg)` et l'assigner à `pipe.transformer`.
6. **Cache disque** (optionnel) : `transformer.save_pretrained(".lampyre_cache/transformer_nf4")` (sérialisation bnb 4-bit supportée) pour éviter de re-quantifier 15 Go à chaque lancement.
7. **UI** : ajouter les options `fp8_storage`, `int8_wo` et `nf4` au sélecteur `optQuantization` (`frontend/index.html:572-576`) → renommer le champ « Format des poids du transformer » ; traductions dans `frontend/i18n.js:163`. Griser `nf4` si `bitsandbytes` est absent (info exposée par `get_vram_and_model_info`).
8. **Repli** : si l'import, la quantification ou le premier appel du pipeline échoue (NaN, erreur noyau Pascal), décharger, logger, puis recharger en `fp8_storage`.

---

## 6. Phase C — Transformer résident en VRAM (cartes 8 Go)

**Objectif** : supprimer **tout** transfert du transformer pendant les étapes, et même entre retouches successives.

### C1. Résolution du placement

```python
def resolve_transformer_placement(
    tuning, transformer_bytes: int, free_vram_mb_after_te_offload: float,
    max_edit_side: int, reference_count: int,
) -> str:
    activation_mb = estimate_dit_activation_mb(max_edit_side, reference_count)
    margin_mb = 600  # cuBLAS workspace + fragmentation + WDDM
    if transformer_bytes / MIB + activation_mb + margin_mb <= free_vram_mb_after_te_offload:
        return "resident"
    return "stream"
```

`estimate_dit_activation_mb()` : nombre de tokens `N = (W/16)·(H/16)·(1 + reference_count) + gist_tokens(≤512)`, puis pic ≈ `N · dim(3584) · 2 octets · k`, avec `k` (≈ 12–16, MLP + QKV + résidus) **calibré en B0** à partir du pic VRAM mesuré.

Valeurs indicatives (à confirmer en B0) :

| Carte | VRAM libre (WDDM) | NF4 résident (4,2 Go + activations 768 px) | FP8/INT8 résident (7,6 Go) |
|---|---|---|---|
| 8 Go | ~6,5–7,0 Go | **Oui** | Non |
| 6 Go | ~4,8–5,3 Go | **Limite** → seulement si `max_edit_side ≤ 640` | Non |

### C2. Cohabitation avec Qwen3-VL et le VAE

- Pendant `encode_prompt`, le transformer résident occupe ~4,2 Go : Qwen3-VL doit rester en streaming par couche (`QwenLayerStreamer`) avec `qwen_resident_vram_mb` réduit à `free - transformer - 800 Mo`.
- VAE : sur 8 Go, résident si `free_after_transformer ≥ 900 Mo` (VAE FP32 0,62 Go + tuiles VAE) ; sinon offload `leaf_level` comme aujourd'hui.
- Entre retouches : **ne pas** décharger le transformer (aucun `pipe.to("cpu")`). `flush_vram()` libère seulement le cache allocateur.
- Ordre de déchargement vers Kandinsky SR (`backend/upscaling.py:931-1047`) : le transformer NF4 résident doit être libéré avant le chargement SR (comportement actuel `unload_model()` → OK) ; la restauration après SR recharge depuis le cache NF4 disque (B3.6).

### C3. Garde-fous

- Après chargement : `torch.cuda.mem_get_info()`. Si la VRAM libre est inférieure à `activation_mb + margin_mb`, basculer en `stream` (et donc en `fp8_storage`, puisque NF4 ne se streame pas).
- Au premier `torch.cuda.OutOfMemoryError` en placement résident : `flush_vram()`, réduire `max_edit_side` de 128 px pour la session et réessayer une fois. En cas de nouvel échec, recharger en `stream` + `fp8_storage` et logger.

**Gain attendu (8 Go, NF4 résident)** : débruitage limité par le calcul (plus aucun transfert) ; ×2,5 à ×4 vs l'actuel selon le lien PCIe.

---

## 7. Récapitulatif des stratégies par carte (après implémentation)

| Carte | Format | Placement | Épinglage | Gain estimé vs actuel |
|---|---|---|---|---|
| 8 Go Ampere/Ada (RTX 3060 Ti, 3070, 4060) + bitsandbytes | `nf4` | `resident` | — (TE : PinBudget) | **×2,5–×4** |
| 8 Go sans bitsandbytes | `fp8_storage` / `int8_wo` | `stream` | `prepin` si RAM ≥ ~20 Go libres, sinon `partial` | ×1,8–×2,2 |
| GTX 1070 Ti 8 Go (Pascal) | `nf4` (compute FP32) si B0 OK, sinon `fp8_storage` (compute FP16 → **vérifier** la pénalité FP16 1/64 : préférer compute FP32 si plus rapide) | `resident` / `stream` | idem | ×1,5–×3 |
| 6 Go Turing (RTX 2060, GTX 1660) | `fp8_storage` / `int8_wo` | `stream` (ou `resident` NF4 si `max_edit_side ≤ 640`) | `prepin` / `partial` | ×1,6–×2 |
| ≥ 12 Go / CPU | inchangé | inchangé | inchangé | — |

---

## 8. Plan de tests

### 8.1. Tests unitaires (sans GPU, `pytest`) — dans `tests/test_legacy_gtx_optimizations.py` ou un nouveau `tests/test_small_vram_tuning.py`

1. **Gating** `resolve_small_vram_tuning` :
   - RTX 3060 Ti 8192 Mo → actif, profil `8gb` ; RTX 2060 6144 Mo → actif, `6gb` ;
   - RTX 4070 12 Go / RTX 5090 / CPU → `None` ;
   - `small_vram_optimizations="off"` → `None` ;
   - GTX 1660 → actif **et** valeurs legacy prioritaires (`text_encoder_image_size=512`).
2. **Épinglage** : `transformer_bytes ≤ budget` → `prepin` ; au-dessus → `partial` ; `transformer_pinning="off"` → `on_the_fly` ; `apply_group_offloading` mocké, appelé avec `low_cpu_mem_usage=False` en `prepin`.
3. **Format** : chaîne `auto` (`nf4` → `int8_wo` → `fp8_storage` → `native`) selon disponibilité mockée de bitsandbytes / torchao et placement ; `bnb_int8` refusé sur SM 6.1 (test existant conservé).
4. **Garde-fou P3** : un transformer mock avec `is_loaded_in_4bit=True` ne reçoit **jamais** `apply_group_offloading` ni `CudaBlockStreamer`.
5. **Placement** : `resolve_transformer_placement` → `resident` / `stream` aux bornes (6 Go vs 8 Go, 640 vs 1024 px).
6. **Cache prompt_embeds** : actif sur une RTX 8 Go simulée (aujourd'hui inactif).
7. **Config** : normalisation des 4 nouvelles clés (valeurs invalides → `"auto"`) et présence dans `low_vram_signature`.

Commande : `.\runtime\python.exe -m pytest tests\test_small_vram_tuning.py tests\test_legacy_gtx_optimizations.py -q`

### 8.2. Validation matérielle (A/B)

Pour chaque carte cible, 3 passes à froid et 3 à chaud, crop 768 px, `steps=4`, seed fixe :

| Mesure | Comment |
|---|---|
| Temps `encode_prompt` / `denoise` (et par étape) / `vae_decode` / total | logs A3 |
| Pic VRAM | `torch.cuda.max_memory_allocated()` + `nvidia-smi` (WDDM) |
| Pic RAM et RAM épinglée | `psutil` + `PinBudget.used_bytes` |
| Qualité | PSNR/SSIM vs `native` + revue visuelle des 10 retouches de référence |
| 3 variantes multi-seed | doit montrer le cache `prompt_embeds` (« [CACHE PROMPT] ») |
| Mode HQ (tuiles) | temps total sur une image 4K |

Configurations comparées : `small_vram_optimizations=off` (référence T₀) → A1+A2 → +B1 → +B2 → +B3/C.

---

## 9. Ordre d'implémentation et estimation

| Étape | Contenu | Dépendances | Risque | Effort |
|---|---|---|---|---|
| 0 | A3 (chronométrage + PCIe) + mesures T₀ | — | Très faible | 0,5 j |
| 1 | §3.1–3.3 `SmallVRAMTuning` + réglages + télémétrie | 0 | Faible | 1 j |
| 2 | A2 (généralisation cache / pinning Qwen) | 1 | Faible | 0,5 j |
| 3 | A1 (épinglage persistant transformer) | 1 | Faible | 1 j |
| 4 | B0 spike formats sur vraies cartes | 0 | — | 1–2 j |
| 5 | B1 `fp8_storage` (+ cache disque) | 3, 4 | Moyen (qualité) | 1,5 j |
| 6 | B3 `nf4` transformer seul + garde-fou P3 + UI | 4 | Moyen | 2 j |
| 7 | C placement résident 8 Go | 6 | Moyen (OOM) | 1,5 j |
| 8 | B2 `int8_wo` (si B0 favorable) | 4 | Moyen (Windows) | 1 j |
| 9 | Mise à jour README (section VRAM), docs, tests | tous | — | 0,5 j |

---

## 10. Risques et mitigations

| Risque | Mitigation |
|---|---|
| Dégradation visuelle FP8 (pas d'échelle par canal) | Exclusions de modules sensibles ; préférer `int8_wo` si B0 le valide ; réglage manuel `native` |
| bitsandbytes indisponible / noyau absent sur Pascal ou cu128 | Détection à l'import + repli automatique `fp8_storage` ; option grisée dans l'UI |
| Épinglage massif qui fige Windows (RAM 16 Go) | Budget plafonné à 40 % de la RAM libre (`resolve_pinning_budget`) ; mode `partial` ; `transformer_pinning=off` |
| OOM en placement résident (crops variables, références multiples) | Estimation calibrée + marge ; repli `stream` au premier OOM ; réduction de `max_edit_side` pour la session |
| Conflit layerwise casting × `CudaBlockStreamer` | Test d'intégration dtype/device ; repli sur `apply_group_offloading` `prepin` |
| Régression sur cartes ≥ 12 Go | Gating capacitaire strict (`profile in ("6gb","8gb")`) + tests de non-activation |
| Temps de premier chargement allongé (conversion FP8/NF4) | Caches disque `.lampyre_cache/transformer_{fp8,nf4}` invalidés par hash de révision |

---

## 11. Fichiers impactés (synthèse)

- `requirements.txt` — `bitsandbytes` (et `torchao` optionnel après B0)
- `backend/hardware.py` — `SmallVRAMTuning`, `resolve_small_vram_tuning`, `query_pcie_link`, `estimate_dit_activation_mb`, `resolve_transformer_placement`
- `backend/config.py`, `backend/low_vram/config.py` — nouveaux réglages + normalisation
- `backend/engine.py` — `load_model` (chargement transformer séparé en NF4, signature), `_apply_memory_optimizations` (format, épinglage, placement, garde-fou bnb), généralisation A2, télémétrie, chronométrage
- `backend/low_vram/manager.py` — mêmes règles en mode Low-VRAM, garde-fou bnb, extraction de l'installation du `CudaBlockStreamer`
- `backend/low_vram/quantization.py` — mode `auto` capacitaire, transformer seul, TorchAo
- `backend/low_vram/streaming.py` — compatibilité layerwise casting
- `frontend/index.html`, `frontend/settings.js`, `frontend/i18n.js` — sélecteur de format, épinglage, placement, affichage PCIe
- `tests/test_small_vram_tuning.py` (nouveau) — §8.1
- `README.md` — section matériel / VRAM
