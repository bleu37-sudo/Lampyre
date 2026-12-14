# Plan d'optimisation ciblé — NVIDIA GTX 1660 (6 Go) & GTX 1070 Ti (8 Go)

## 1. Objectif et périmètre

Accélérer et stabiliser les traitements IA locaux de Lampyre (**Fibo 2.0 Edit Turbo**, **Qwen3-VL** et **Kandinsky ImageSR 2.0**) spécifiquement pour deux cartes NVIDIA GTX sans Tensor Cores :

- **NVIDIA GeForce GTX 1660** (et variantes `1660 Ti` / `1660 SUPER`) — **Turing TU116, SM 7.5, 6 Go VRAM**
- **NVIDIA GeForce GTX 1070 Ti** — **Pascal GP104, SM 6.1, 8 Go VRAM**

**Contrainte stricte de déclenchement (gating)** : toutes les optimisations spécifiques à ce plan doivent être **conditionnées à la détection explicite** d'une GTX 1660 ou d'une GTX 1070 Ti. Aucune carte RTX (20/30/40/50 — Turing RT, Ampere, Ada, Blackwell) ni le mode CPU ne doivent subir de changement de comportement.

---

## 2. Profils matériels et goulots d'étranglement réels

| Caractéristique | GTX 1660 (6 Go) | GTX 1070 Ti (8 Go) | Conséquence directe dans Lampyre |
|---|---|---|---|
| Architecture / Compute Capability | Turing (TU116) / **SM 7.5** | Pascal (GP104) / **SM 6.1** | Pas de Tensor Cores, pas de BF16 matériel, pas de FlashAttention-2 (SM 8.0+), pas de FP8 natif (SM 8.9+) |
| VRAM totale / libre sous Windows WDDM | 6 Go / **~4,8–5,2 Go** | 8 Go / **~6,5–7,0 Go** | `Fibo-2.0-edit-turbo` pèse **~23,7 Go** (DiT 15,1 Go + Qwen3-VL 8,3 Go + VAE 0,6 Go FP32) : le streaming PCIe 3.0 est inévitable |
| Débit FP16 natif | **2× le FP32** (unités FP16 Turing) | **1/64 du FP32** (bridé sur GP104) | Sur 1660 : FP16 pur optimal. Sur 1070 Ti : stocker les poids en FP16 (divise par 2 VRAM & PCIe) mais accumuler en **FP32** |
| Backend SDPA PyTorch 2.6 | `mem_efficient` (CUTLASS) **disponible** en FP16 | `mem_efficient` **indisponible** → fallback `math` (O(N²) VRAM) | Sur 1660 : privilégier `mem_efficient`. Sur 1070 Ti : limiter la taille de séquence / découper l'attention |
| Quantification `bitsandbytes` | **NF4 4-bit** et **INT8** supportés | **NF4 4-bit** (compute FP32) ; **INT8 (`LLM.int8()`) incompatible** (requiert SM ≥ 7.0) | Ne jamais activer `LLM.int8()` sur GTX 1070 Ti |
| Bande passante PCIe 3.0 x16 | ~10–12 Go/s effectifs | ~10–12 Go/s effectifs | Transférer 15,1 Go de DiT × 4 étapes = **~5–6 s de transfert pur** hors calcul ; réduire la taille des poids et utiliser du `pin_memory` est prioritaire |

---

## 3. Audit des optimisations : utiles vs écartées

### 3.1. Optimisations VALIDÉES (gain réel vérifié dans le codebase)

| # | Optimisation | Cible | Impact attendu | Risque |
|---|---|---|---|---|
| **O1** | Détection & gating strict `legacy_gtx_tier` (`gtx_1660` / `gtx_1070_ti`) | 1660 & 1070 Ti | Isolation totale des autres GPU | Très faible |
| **O2** | Offload par couche (36 blocs) de Qwen3-VL en mode Low-VRAM (au lieu de `leaf_level` 713 feuilles dans `backend/low_vram/manager.py`) | 1660 & 1070 Ti | **~10× à 14× plus rapide** sur l'encodage prompt en mode Low-VRAM | Faible |
| **O3** | Épinglage RAM (`pin_memory`) borné par budget pour Qwen3-VL (`backend/offload.py`) + transfert asynchrone | 1660 & 1070 Ti | **-25 % à -40 %** sur le temps de transfert PCIe de Qwen3-VL | Faible |
| **O4** | Réduction adaptative de `text_encoder_image_size` (`512 px` au lieu de `768 px`) | 1660 & 1070 Ti | **-30 % à -45 %** de tokens visuels dans Qwen3-VL (temps + VRAM) | Faible |
| **O5** | Cache LRU de `prompt_embeds` pour les multi-rendus (même crop + même prompt, seeds différentes) | 1660 & 1070 Ti | **-4 à -6 s par variante** (saute totalement Qwen3-VL à partir de la 2ᵉ variante) | Faible |
| **O6** | Backend SDPA & précision matmul adaptés à l'architecture (`mem_efficient` FP16 sur 1660 ; accumulation FP32 + attention découpée sur 1070 Ti) | 1660 (SM 7.5) vs 1070 Ti (SM 6.1) | Évite le pic VRAM O(N²) sur 1660 et la pénalité FP16 1/64 sur 1070 Ti | Faible |
| **O7** | Adaptation de `Kandinsky ImageSR 2.0` sans BF16 matériel (`backend/upscaling.py` + `backend/engine.py`) | 1660 & 1070 Ti | Supprime l'émulation BF16 logicielle très lente lors de l'agrandissement ×2/×4 | Moyen |
| **O8** | Réglages mémoire & résolutions par défaut dédiés par tier (`max_edit_side`, plafond CUDA, `num_blocks_per_group`, VAE résident sur 1070 Ti) | 1660 (6 Go) vs 1070 Ti (8 Go) | Stabilité WDDM + moins de synchronisations sur 1070 Ti (8 Go) | Très faible |
| **O9** | Quantification GPU 4-bit NF4 (`bitsandbytes`, optionnelle avec fallback FP16 automatique) | 1660 (NF4/INT8) & 1070 Ti (NF4 compute FP32) | **×2 à ×3 en vitesse globale** (DiT 15,1 Go → ~4,5 Go, Qwen3-VL 8,3 Go → ~2,6 Go) | Moyen |

### 3.2. Fausses bonnes idées ÉCARTÉES après vérification

- **`torch.ao.quantization.quantize_dynamic(..., qint8)`** (déjà présent dans `backend/low_vram/quantization.py`) : backend **CPU uniquement**, inutilisable pour accélérer CUDA.
- **FP8 (`float8_e4m3fn` / `float8_e5m2`)** : non supporté matériellement sur SM 7.5 et SM 6.1 (requiert Ada Lovelace SM 8.9+).
- **FlashAttention-2** : requiert Ampere SM 8.0+.
- **`torch.compile()` / Triton** : Triton ne supporte pas Pascal SM 6.1, et sous Windows avec offload bloc par bloc, `torch.compile` déclenche des recompilations coûteuses et augmente la consommation VRAM.
- **Cache `prompt_embeds` entre tuiles différentes** (`tiles` / `global_then_hr_tiles`) : **invalide** car `BriaFibo2Pipeline` utilise `Qwen3VLForConditionalGeneration` (modèle Vision-Langage) dont les embeddings dépendent de l'image de chaque tuile. Le cache n'est valide que lorsque l'image et le prompt sont identiques (ex. multi-variantes / multi-seeds).
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** : non supporté sur Windows dans PyTorch 2.6 CUDA 12.4.
- **`cudnn.benchmark = True`** : contre-productif car les dimensions de crops varient d'une retouche à l'autre (déjà désactivé volontairement dans `backend/engine.py`).

---

## 4. Architecture du gating matériel (déclenchement exclusif)

### 4.1. Nouveau détecteur dans `backend/hardware.py`

Ajouter une fonction pure et testable :

```python
LEGACY_GTX_TIERS = ("gtx_1660", "gtx_1070_ti")

def detect_legacy_gtx_tier(
    gpu_name: str,
    compute_capability: str,
    total_vram_mb: float,
) -> str | None:
```

**Règles de détection strictes** :
1. Normaliser `gpu_name` en minuscules.
2. **Tier `"gtx_1660"`** activé **uniquement** si :
   - `re.search(r"\bgtx\s*1660\b", name)` correspond (`GTX 1660`, `GTX 1660 Ti`, `GTX 1660 SUPER`)
   - **ET** `compute_capability == "7.5"` (ou vide lors d'un test unitaire sans CUDA)
   - **ET** `total_vram_mb <= 6700` (si > 0)
3. **Tier `"gtx_1070_ti"`** activé **uniquement** si :
   - `re.search(r"\bgtx\s*1070\s*ti\b", name)` correspond
   - **ET** `compute_capability == "6.1"`
   - **ET** `total_vram_mb <= 8700` (si > 0)
4. Pour **toute autre carte** (RTX 2060/3060/4070/5090, GTX 1080, CPU, etc.), retourner **`None`**.

### 4.2. Profil déclaratif associé (`LegacyGTXSpec`)

Créer une dataclass immuable `LegacyGTXSpec` dans `backend/hardware.py` :

| Champ | `gtx_1660` (Turing SM 7.5, 6 Go) | `gtx_1070_ti` (Pascal SM 6.1, 8 Go) |
|---|---|---|
| `tier` | `"gtx_1660"` | `"gtx_1070_ti"` |
| `default_max_edit_side` | `768` (préserve le détail HD natif) | `768` |
| `text_encoder_image_size` | `512` | `512` |
| `vram_cap_ratio` / `vram_cap_max_mb` | `0.86` / `5350.0` | `0.88` / `6800.0` |
| `vae_resident_cuda` | `False` (offload CPU) | `True` (résident CUDA, ~620 Mo FP32) |
| `transformer_blocks_per_group` | `1` | `2` si VRAM libre ≥ 6200 Mo sinon `1` |
| `prefetch_blocks` | `1` | `1` |
| `pin_text_encoder` | `True` | `True` |
| `sdpa_mode` | `"mem_efficient_fp16"` | `"pascal_fp32_accumulate"` |
| `allow_fp16_reduced_precision_reduction` | `True` | `False` |
| `supported_gpu_quantization` | `("nf4", "int8")` | `("nf4",)` (jamais `int8`) |
| `nf4_compute_dtype` | `"float16"` | `"float32"` |
| `sr_allow_fp16_baked_modulation` | `True` | `True` |

### 4.3. Contrôle utilisateur et télémétrie
- Ajouter un réglage optionnel `legacy_gtx_optimizations` dans `backend/config.py` (`"auto"` par défaut, valeurs `"auto" | "off"`).
  - `"auto"` : active automatiquement si `detect_legacy_gtx_tier(...) is not None`.
  - `"off"` : permet de désactiver les optimisations dédiées pour benchmark A/B ou diagnostic.
- Exposer `legacy_gtx_tier` et les options actives dans `get_vram_and_model_info()` (`backend/engine.py`) et dans le panneau **Réglages & VRAM** (lecture seule informative : ex. `Optimisations dédiées : GTX 1660 (Turing 6 Go)`).

---

## 5. Plan d'implémentation détaillé par phase

### Phase 1 — Gating matériel, réglages par tier et télémétrie (Fondations)

**Fichiers concernés** :
- `backend/hardware.py`
- `backend/config.py`
- `backend/engine.py`

**Actions** :
1. Implémenter `LegacyGTXSpec`, `detect_legacy_gtx_tier()` et `resolve_legacy_gtx_spec()` dans `backend/hardware.py`.
2. Adapter `resolve_max_edit_side()` dans `backend/hardware.py` pour accepter `legacy_spec: LegacyGTXSpec | None = None` :
   - Si l'utilisateur a laissé `max_edit_side == 0` (auto) et `legacy_spec` est actif, retourner `legacy_spec.default_max_edit_side` (`640` sur GTX 1660, `768` sur GTX 1070 Ti).
   - Si l'utilisateur a choisi une valeur manuelle (≥ 256), toujours respecter son choix.
3. Adapter `_configure_vram_fraction()` dans `backend/engine.py` pour utiliser `legacy_spec.vram_cap_ratio` et `legacy_spec.vram_cap_max_mb` lorsque `legacy_spec` est actif.
4. Dans `_apply_memory_optimizations()` (`backend/engine.py`), lorsque `legacy_spec` est actif :
   - Sur `gtx_1070_ti` : placer le VAE en CUDA résident et passer `num_blocks_per_group=2` si `free_vram >= 6200` Mo (repli sur `1` sinon).
   - Sur `gtx_1660` : conserver VAE offloaded et `num_blocks_per_group=1`.
5. Exposer `legacy_gtx_tier` et `legacy_gtx_active` dans `get_vram_and_model_info()`.

---

### Phase 2 — Accélération de Qwen3-VL (`text_encoder`) : offload par couche, pinning RAM et résolution VLM

**Fichiers concernés** :
- `backend/offload.py`
- `backend/low_vram/manager.py`
- `backend/engine.py`
- `backend/editing.py`, `backend/tiling_edit.py`, `backend/tiling_selective.py`

**Actions** :
1. **Épinglage RAM borné dans `backend/offload.py`** :
   - Ajouter un paramètre optionnel `pin_budget_bytes: int = 0` (ou un tracker partagé `PinBudget`) à `attach_layer_offload()`.
   - Lorsque `legacy_spec` est actif et `pin_text_encoder=True`, épingler les tenseurs CPU des couches de Qwen3-VL via `tensor.pin_memory()` dans la limite du budget RAM sûr (`resolve_pinning_budget()` existant dans `backend/low_vram/pinning.py`, plafonné à 40 % de la RAM libre sous Windows).
   - Ajouter un repli silencieux en mémoire pageable en cas de `MemoryError` / `RuntimeError`.
2. **Corriger la régression `leaf_level` en mode Low-VRAM (`backend/low_vram/manager.py`)** :
   - Dans `LowVRAMManager.apply_load_strategy()`, lorsque `legacy_spec` est actif et que `text_encoder` possède `model.language_model.layers`, remplacer `apply_group_offloading(te, offload_type="leaf_level")` (713 feuilles) par l'offload par couche (36 blocs) avec pinning borné (et garder les handles dans `self._text_encoder_handles` pour un nettoyage propre dans `close()`).
3. **Réduire `text_encoder_image_size` sur GTX 1660 / 1070 Ti** :
   - Centraliser le calcul dans une méthode `engine._resolve_text_encoder_image_size(target_side)` appelée par `editing.py`, `tiling_edit.py` et `tiling_selective.py`.
   - Comportement normal (`legacy_spec is None`) : inchangé (`min(768, max(256, target_side))`).
   - Avec `legacy_spec` actif : `min(legacy_spec.text_encoder_image_size, max(256, target_side))` → plafond **512 px** pour Qwen3-VL (la résolution du DiT/VAE reste intacte).

---

### Phase 3 — Cache des embeddings `prompt_embeds` pour les multi-rendus (variantes de seed)

**Fichiers concernés** :
- `backend/engine.py`

**Actions** :
1. Vérifier dynamiquement dans `_get_pipe_call_params()` si le pipeline accepte `prompt_embeds` (et `encode_prompt` sur `self.pipe`).
2. Lorsque `legacy_spec` est actif et que `self.pipe` expose `encode_prompt` + accepte `prompt_embeds` :
   - Maintenir un mini-cache LRU en RAM CPU (`max_entries=2`, vidé dans `unload_model()`).
   - Clé de cache : `(prompt, width, height, reference_count, sha256(input_image.tobytes()))`.
   - Lors d'un appel `_call_pipeline_adaptively()` avec cache **HIT** (cas typique des multi-variantes sur le même masque avec seeds différentes) : passer directement `prompt_embeds` (transférés sur CUDA) au pipeline sans ré-exécuter Qwen3-VL.
   - Si le pipeline ne supporte pas `prompt_embeds` ou lève `TypeError`, retomber silencieusement sur l'appel standard.

---

### Phase 4 — Optimisation SDPA & arithmétique spécifique Turing SM 7.5 vs Pascal SM 6.1

**Fichiers concernés** :
- `backend/hardware.py`
- `backend/engine.py`

**Actions** :
1. Créer un gestionnaire de contexte `legacy_cuda_math_context(torch_module, legacy_spec)` :
   - Si `legacy_spec is None` : `nullcontext()` (aucun effet sur les autres cartes).
   - Si `legacy_spec.tier == "gtx_1660"` (Turing SM 7.5) :
     - Utiliser `torch.nn.attention.sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])` (priorité au noyau CUTLASS `mem_efficient` en FP16, désactivation explicite de FlashAttention indisponible).
     - Conserver `allow_fp16_reduced_precision_reduction = True`.
   - Si `legacy_spec.tier == "gtx_1070_ti"` (Pascal SM 6.1) :
     - Configurer `torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False` pour garantir l'accumulation FP32 cuBLAS et éviter les chutes de débit FP16 / NaN sur GP104.
     - Utiliser `torch.nn.attention.sdpa_kernel([SDPBackend.MATH])` (évite les tentatives/warnings de noyaux SM 7.5+ indisponibles) et activer `pipe.enable_attention_slicing("auto")` si disponible sur le pipeline pour borner les pics VRAM O(N²).
2. Envelopper l'appel `invoke_pipeline()` dans `_call_pipeline_adaptively()` avec ce contexte.

---

### Phase 5 — Optimisation de Kandinsky ImageSR 2.0 sans BF16 matériel

**Fichiers concernés** :
- `backend/upscaling.py`
- `backend/engine.py`

**Actions** :
1. Dans `KandinskyImageSRBakedTransformer3DModel.forward()` (`backend/upscaling.py:337`) :
   - Actuellement, `baked_visual_modulation` exige strictement `torch.bfloat16` et lève `ValueError` sinon.
   - Or `KandinskyImageSRBakedBlock.forward()` (`backend/upscaling.py:194-224`) convertit déjà `scale`, `shift`, `gate`, `visual_embed` en `.float()` (FP32) pour les calculs de modulation !
   - Autoriser `torch.float16` en plus de `torch.bfloat16` lorsque `hidden_states.dtype == torch.float16` et que l'autocast CUDA actif est en `torch.float16` (et que `visual_modulation_table` est en `float16`).
2. Dans `FiboTurboEngine.load_sr_model()` (`backend/engine.py:417`) :
   - Si `legacy_spec` est actif (et `not cuda_arch["bf16_supported"]`) : charger Kandinsky ImageSR en **`torch.float16`** (avec VAE en `float32` si nécessaire contre les artefacts FP16, ou `float16` validé) au lieu du `torch.bfloat16` codé en dur.
   - Pour toutes les autres cartes compatibles BF16 : conserver `torch.bfloat16` inchangé.
3. Ajouter une vérification de sortie (détection NaN/Inf/image noire sur la 1ʳᵉ tuile) avec repli automatique en `bfloat16` si une anomalie numérique apparaissait.

---

### Phase 6 — Quantification GPU 4-bit NF4 / INT8 optionnelle (gain majeur PCIe 3.0)

**Fichiers concernés** :
- `requirements.txt` (optionnel ou dépendance conditionnelle `bitsandbytes>=0.45.0`)
- `backend/low_vram/config.py`
- `backend/low_vram/quantization.py`
- `backend/engine.py`

**Actions** :
1. Étendre `QUANTIZATION_MODES` dans `backend/low_vram/config.py` : `("none", "auto", "qint8", "bnb_nf4", "bnb_int8")`.
2. En mode `"auto"` :
   - Si `legacy_spec is None` : pas de quantification imposée (`"none"`).
   - Si `legacy_spec.tier == "gtx_1660"` et `bitsandbytes` est installé : proposer/appliquer **`bnb_nf4`** (`bnb_4bit_quant_type="nf4"`, `bnb_4bit_use_double_quant=True`, `bnb_4bit_compute_dtype=torch.float16`) sur le `transformer` (15,1 Go → ~4,5 Go) et optionnellement `text_encoder` (8,3 Go → ~2,6 Go).
   - Si `legacy_spec.tier == "gtx_1070_ti"` et `bitsandbytes` est installé : proposer/appliquer **`bnb_nf4`** avec **`bnb_4bit_compute_dtype=torch.float32`** (et **interdire explicitement `bnb_int8`** sur SM 6.1 avec message clair).
3. **Chargement natif quantifié via `DiffusersBitsAndBytesConfig` / `TransformersBitsAndBytesConfig`** dans `_load_pipeline_with_fallback()` (`backend/engine.py`) :
   - Ne pas quantifier *après* chargement complet en RAM (trop coûteux), mais passer `quantization_config` au chargement du `transformer` / `text_encoder`.
   - En cas d'absence de `bitsandbytes` ou d'échec du noyau CUDA (ex. pilote ancien sur Pascal), journaliser clairement et retomber automatiquement en FP16 standard.
4. **Compatibilité streaming** : vérifier que les paramètres quantifiés (`Params4bit` + `quant_state`) sont transférés proprement par `apply_group_offloading` / `CudaBlockStreamer` sans perdre `quant_state`. Si un conflit est détecté, désactiver le streamer custom au profit de `apply_group_offloading` compatible bitsandbytes.

---

## 6. Stratégie de tests et de validation

### 6.1. Tests unitaires (sans GPU requis, exécutables par `pytest`)
Créer `tests/test_legacy_gtx_optimizations.py` couvrant :
1. **Matrice de gating strict** (`detect_legacy_gtx_tier`) :
   - `NVIDIA GeForce GTX 1660` (SM 7.5, 6144 Mo) → `"gtx_1660"`
   - `NVIDIA GeForce GTX 1660 SUPER` / `GTX 1660 Ti` (SM 7.5, 6144 Mo) → `"gtx_1660"`
   - `NVIDIA GeForce GTX 1070 Ti` (SM 6.1, 8192 Mo) → `"gtx_1070_ti"`
   - `NVIDIA GeForce RTX 2060` (SM 7.5, 6144 Mo) → **`None`**
   - `NVIDIA GeForce RTX 3060` / `RTX 4070` / `RTX 5090` → **`None`**
   - `NVIDIA GeForce GTX 1070` (non-Ti) / `GTX 1080` → **`None`**
   - `legacy_gtx_optimizations="off"` → **`None`** même sur GTX 1660 / 1070 Ti.
2. **Résolutions & budgets** :
   - `resolve_max_edit_side` renvoie `640` sur `gtx_1660`, `768` sur `gtx_1070_ti`, respecte un override manuel, et reste inchangé si `legacy_spec is None`.
   - `text_encoder_image_size` plafonné à `512` uniquement avec `legacy_spec`.
3. **Offload & pinning** :
   - `attach_layer_offload` épingle dans la limite du budget et bascule proprement en pageable si `pin_memory()` échoue.
   - `LowVRAMManager` utilise l'offload par couche (36 blocs) pour `text_encoder` lorsque `legacy_spec` est actif et libère les hooks dans `close()`.
4. **SDPA & Pascal FP32** :
   - `legacy_cuda_math_context` est un no-op si `legacy_spec is None`, configure `mem_efficient` sur `gtx_1660`, et désactive `allow_fp16_reduced_precision_reduction` sur `gtx_1070_ti`.
5. **Quantification** :
   - Rejet explicite de `bnb_int8` sur `gtx_1070_ti` (SM 6.1).
   - Fallback propre vers FP16 si `bitsandbytes` est absent.
6. **Kandinsky ImageSR** :
   - `KandinskyImageSRBakedTransformer3DModel.forward()` accepte `float16` autocast lorsque le modèle est en FP16 (SM < 8.0), tout en continuant d'exiger la cohérence `dtype == autocast_dtype`.
7. **Cache `prompt_embeds`** :
   - Hit sur même image + même prompt + seed différente ; miss dès que l'image change (ex. tuile suivante).

### 6.2. Validation matérielle (benchmark A/B sur vraies cartes)
Pour chaque carte (**GTX 1660 6 Go** et **GTX 1070 Ti 8 Go**), mesurer avec `legacy_gtx_optimizations="off"` vs `"auto"` :
- Temps d'encodage prompt (`text_encoder`)
- Temps total d'une retouche standard (`steps=4`)
- Temps de 3 variantes multi-seeds (validation du cache `prompt_embeds`)
- Temps d'un agrandissement ×2 avec Kandinsky ImageSR
- Pic VRAM (`last_peak_vram_mb`) et absence de débordement WDDM (vérifié dans le Gestionnaire des tâches → *Mémoire GPU partagée* stable).
- Contrôle qualité visuel : absence d'images noires, de NaN ou de dérive chromatique (notamment en NF4 et sur ImageSR FP16).

---

## 7. Ordre de mise en œuvre recommandé

1. **Lot 1 (gains rapides, risque minimal, zéro nouvelle dépendance)** : Phases **1 + 2 + 3 + 4** (gating strict, offload par couche Qwen3-VL en Low-VRAM, pinning RAM, `text_encoder_image_size=512`, cache `prompt_embeds` multi-variantes, contexte SDPA/Pascal).
2. **Lot 2 (upscaling sans BF16)** : Phase **5** (Kandinsky ImageSR en FP16 sur GTX 1660 / 1070 Ti avec garde-fou anti-NaN).
3. **Lot 3 (gain majeur ×2 à ×3 sur le temps de rendu)** : Phase **6** (quantification GPU NF4 4-bit via `bitsandbytes`, optionnelle avec fallback FP16 automatique).
