# Plan — FIBO 2.0 Edit Turbo plus rapide et plus léger sur petites cartes (GTX 1660 → RTX 3060)

> Complète [plan-acceleration-fibo-6-8go.md](./plan-acceleration-fibo-6-8go.md).
> Révision 3 : **implémenté et vérifié sur machine réelle** (voir §12). La révision 2 avait vérifié le plan contre l'architecture de Lampyre 3.7.11 (diffusers 0.43.0, transformers 5.27.0, bitsandbytes 0.51.0, torchao absent du runtime).
> Chaque phase précise les modifications exactes, les régressions possibles et leurs garde-fous. Le §2 liste les points bloquants trouvés dans la révision 1 et la manière dont ils sont corrigés.

## 1. Constat

| Composant | Format officiel (`briaai/Fibo-2.0-edit-turbo`) | Taille |
|---|---|---|
| `transformer` (`BriaFibo2Transformer2DModel`, 8,1 B) | BF16, 2 shards | 16,25 Go |
| `text_encoder` (Qwen3-VL-4B-Instruct, `tie_word_embeddings=true`) | BF16 | 8,88 Go |
| `vae` (FLUX.2) + processor + fonts | BF16 | 0,35 Go |
| **Total téléchargé** | dépôt complet, sans filtre ([`download_model`](../backend/engine.py#L719)) | **~25,5 Go** |

Toutes les quantifications actuelles (NF4, INT8, FP8 stockage) sont appliquées **au chargement**, à partir du BF16. Elles réduisent la VRAM, mais ni le disque ni le téléchargement.

La RTX 3060 12 Go n'a droit à aucune optimisation :
- `resolve_profile` la classe en `high` ([hardware.py](../backend/hardware.py#L917)) ;
- `resolve_small_vram_tuning` renvoie `None` au-delà de 9 200 Mo ([hardware.py](../backend/hardware.py#L188)) ;
- le placement direct n'existe qu'à partir de 23 Go ([engine.py](../backend/engine.py#L1092)).

Elle **streame donc 15 Go de BF16 à chaque étape**. Faute de tuning, l'épinglage est en mode `on_the_fly`, et `low_cpu_mem_usage=True` ([engine.py](../backend/engine.py#L1240)) ré-épingle chaque groupe à chaque passage.

## 2. Vérification d'applicabilité — points bloquants de la révision 1

| # | Point | Constat dans le code | Correction intégrée au plan |
|---|---|---|---|
| B1 | Charger un pipeline NF4 pré-quantifié en une fois sur 6 ou 8 Go | Sans `device_map`, diffusers place un modèle bitsandbytes sur `cuda:0` dès le chargement ([bnb_quantizer.py `update_device_map`](../runtime/Lib/site-packages/diffusers/quantizers/bitsandbytes/bnb_quantizer.py#L231)). Le placement sur CPU est **refusé** ([bnb_quantizer.py](../runtime/Lib/site-packages/diffusers/quantizers/bitsandbytes/bnb_quantizer.py#L82)). Text encoder NF4 (2,74 Gio) + transformer NF4 (3,91 Gio) dépassent le plafond 6 Go (5 530 Mo) et 8 Go (6 400 Mo) ([engine.py](../backend/engine.py#L773)). | Chargement **séquentiel** des composants NF4 : text encoder, puis `.to("cpu")`, puis transformer, puis `BriaFibo2Pipeline.from_pretrained(..., text_encoder=te, transformer=tr)`. `Params4bit.to()` déplace bien `quant_state` ([bitsandbytes modules.py](../runtime/Lib/site-packages/bitsandbytes/nn/modules.py#L424)). |
| B2 | L'assistant de prompt dépend du text encoder | `_improve_prompt…` génère du texte avec le text encoder FIBO (`out.logits`, [engine.py](../backend/engine.py#L2541) et [engine.py](../backend/engine.py#L2781)). Il suppose un streamer de couches (`_lampyre_qwen_streamer`), qui **n'existe pas** pour un text encoder bitsandbytes ([engine.py](../backend/engine.py#L1109)). | Pour un text encoder NF4 déplacé sur CPU : helper unique `_ensure_text_encoder_on(device)`, appelé par l'encodage **et** par les deux chemins de l'assistant. Sur 8 Go, le transformer doit libérer la VRAM pendant ce temps (§6.3). Le text encoder NF4 n'est jamais imposé : il reste optionnel (qualité de l'assistant à valider). |
| B3 | Le dépôt communautaire n'a pas de `fonts/` | `_get_local_fonts` lit `MODELS_DIR/fonts` ([engine.py](../backend/engine.py#L1896)). Le dépôt `userisnotavailable/...` ne contient que `fp8/`, `nf4/` et `scripts/`. | `fonts/*`, `processor/*`, `scheduler/*`, `vae/*` et `model_index.json` sont toujours téléchargés depuis le **dépôt officiel** (jeton et licence Bria acceptée, comme aujourd'hui). Seuls les poids NF4 viennent du dépôt communautaire. |
| B4 | Un transformer quantifié sans tuning plante | Chemin standard : `RuntimeError` si `tuning is None` ([engine.py](../backend/engine.py#L1166)). Chemin Low-VRAM : `LowVRAMConfigError` si `weight_format != "nf4"` ([manager.py](../backend/low_vram/manager.py#L340)). La règle `6gb` réécrit `nf4` en `fp8_storage` ([hardware.py](../backend/hardware.py#L199)). | Pour toute variante pré-quantifiée, **forcer** un tuning actif avec `transformer_weight_format="nf4"` et `transformer_placement="resident"`. Variante refusée (repli BF16 officiel) en profil `high`, avec `small_vram_optimizations=off` ou sans bitsandbytes. |
| B5 | 6 Go en NF4 résident | Il faut 3 910 Mio (transformer) + 1 110 Mo (activations à 768 px, [estimate_dit_activation_mb](../backend/hardware.py#L260)) + 1 300 Mo de marge, soit 6,3 Go, pour un plafond de 5 530 Mo. C'est pour cela que le 6 Go a été exclu du NF4 ([hardware.py](../backend/hardware.py#L199)). Avec un téléchargement NF4 seul, il n'existe **plus de BF16** pour revenir au `fp8_storage` en streaming. | Variante allégée **non proposée en 6 Go** tant que le spike matériel (§8.2) n'a pas validé le NF4 résident à ≤ 640 px. Le 6 Go garde le BF16 officiel et `fp8_storage`, sans changement. |
| B6 | `is_model_downloaded` est trop permissif | Il suffit d'un `.safetensors` de plus de 1 Mo ([engine.py](../backend/engine.py#L705)). Un dossier partiel (sans transformer) serait considéré comme prêt. | Vérification de complétude **par variante** (liste de fichiers attendus et tailles), dossier séparé par variante. |

Points vérifiés **sans blocage** :
- **Réécriture de `compute_dtype` sur les `Linear4bit` :** le pattern existe déjà ([`_align_quantized_timestep_embedder`](../backend/engine.py#L964)).
- **Transformer 4 bits détecté comme `nf4` :** `_apply_transformer_weight_format` le fait déjà ([engine.py](../backend/engine.py#L999)).
- **`model_index.json` :** celui du dossier `nf4/` est identique à l'officiel (même OID `e9cb915…`).
- **Ré-écriture de l'index :** `_ensure_valid_model_index` ne le réécrit pas à tort.
- **LoRA :** aucun n'est chargé par Lampyre, donc pas de conflit avec un cache NF4.
- **Encodage du prompt :** il est déjà séparé du débruitage (cache `prompt_embeds`, [engine.py](../backend/engine.py#L1936)). On peut donc déplacer le text encoder entre les deux phases.

## 3. Est-ce la meilleure option ? Comparaison chiffrée

### 3.1. Mesures (micro-benchmark, RTX 5090 + 31 Go de RAM, bitsandbytes 0.51, torch 2.7.1)

Dimensions d'un bloc DiT FIBO : `dim=3584`, FFN 9 536, projections qkv/out/w1/w3/w2. Tokens : 5 120 à 768 px et 8 704 à 1 024 px.

| Mesure | Résultat |
|---|---|
| Linear NF4 (calcul BF16) contre Linear BF16, 768 px | 7,29 ms contre 7,01 ms par bloc, soit **+4 %** |
| Linear NF4 contre BF16, 1 024 px | 12,18 ms contre 11,76 ms par bloc, soit **+4 %** |
| Transfert d'un bloc BF16 (343 Mo) déjà épinglé | 11,9 ms (28,9 Go/s), soit 0,52 s pour 44 blocs |
| Transfert du même bloc avec épinglage à la volée (le cas actuel des cartes > 9,2 Go) | 36,2 ms, soit **1,59 s pour 44 blocs**, à chaque étape |

Ce que ces mesures montrent :
- **Le NF4 ne coûte presque rien en calcul** à ces tailles : la déquantification est négligeable devant les GEMM.
- **L'épinglage à la volée triple le coût du transfert**, même sur PCIe 5 avec une RAM rapide.

### 3.2. Gain réaliste sur RTX 3060 12 Go (estimation, à confirmer en §8.2)

Calcul d'une étape à 1 024 px : environ 185 TFLOP. Une RTX 3060 en BF16 avec accumulation FP32 délivre environ 18 à 25 TFLOPS effectifs, soit **7 à 10 s par étape**. Les transferts, de 1,5 à 3 s par étape en PCIe 4 ou 3, se recouvrent en grande partie avec ce calcul.

| Situation | Goulot actuel | Gain attendu du NF4 résident |
|---|---|---|
| 1 024 px, RAM ≥ 32 Go | calcul, transferts en partie masqués | **×1,1 à ×1,3** |
| ≤ 768 px, RAM ≥ 32 Go | transfert et épinglage (calcul de 2 à 4 s par étape) | **×1,5 à ×2** |
| **RAM ≤ 16 Go** (très courant sur 3060) | **pagination** : transformer BF16 (15,1 Go) et text encoder (8,3 Go), soit 23,4 Go, ne tiennent pas en RAM | **×3 et plus**, car la pagination disparaît : il reste ~9 Go de RAM utilisée |

La révision 1 annonçait ×2 à ×4 ; c'est **corrigé** ci-dessus. Le gain principal sur 12 Go est **la RAM et les petites tailles**, pas le débruitage à 1 024 px.

### 3.3. Alternatives évaluées pour les cartes de 12 Go

| Option | Vitesse | Qualité | RAM requise | Applicable ? |
|---|---|---|---|---|
| **NF4 résident (plan)** | meilleure (0 transfert ; NF4 +4 %) | NF4 (à valider) | **~9 Go** | **oui** (code existant en 8 Go) |
| BF16 en streaming + pré-épinglage (`prepin`) | proche du NF4 à 1 024 px, moins bonne à ≤ 768 px | **native** | ≈ 38 Go **libres** : le budget est limité à 40 % de la RAM libre sous Windows ([pinning.py](../backend/low_vram/pinning.py#L19)) | seulement sur les machines de 64 Go. Possible sans code avec la phase 1 : `transformer_weight_format=native` et épinglage `auto`. |
| BF16 en partie résident (environ la moitié des blocs) | transfert divisé par 2 | native | ~16 Go (pagination à 16 Go de RAM) | nouveau code d'offload ; ne règle pas la RAM |
| FP8 stockage résident (7,6 Go) | proche du NF4 | FP8 sans échelle (non validée) | ~9 Go | **non** : 7,6 + 0,3 + 1,4 + 1,3 ≈ 10,6 Go, soit tout le plafond, sans place pour Qwen |
| INT8 TorchAO résident (7,6 Go) | lent sans `torch.compile` (indisponible ici) | proche du BF16 | ~9 Go | **non** : torchao absent du runtime ; même problème de budget |
| SDNQ, Nunchaku, OrbitQuant, INT8 ConvRot | — | — | — | **non** : Triton, Linux, RTX 30 et plus, ou format ComfyUI (§9) |

**Conclusion : le NF4 résident est la meilleure option par défaut** pour les cartes de 9,2 à 12,8 Go. C'est le seul choix qui réduit à la fois le temps, la VRAM et la RAM avec du code déjà éprouvé en 8 Go. Le BF16 pré-épinglé reste accessible aux utilisateurs qui ont beaucoup de RAM et privilégient la qualité, sans développement supplémentaire.

### 3.4. Source des poids NF4 téléchargés (phase 3) : meilleure option

| Source | Avantages | Inconvénients |
|---|---|---|
| Dépôt communautaire `userisnotavailable/...` | prêt aujourd'hui | auteur inconnu, 0 téléchargement, non verrouillé, peut disparaître |
| **Dépôt hébergé par Lampyre**, généré par le code de la phase 2 | poids **identiques au bit près** au cache local, donc un seul chemin à valider ; révision maîtrisée ; verrouillage d'accès possible, calqué sur celui de Bria | 4,2 Go à publier une fois. **À valider : conditions d'utilisation de Bria.** La CC BY-NC 4.0 autorise le partage non commercial d'adaptations avec attribution, mais la page d'accès impose aussi « BRIA's Privacy Policy and Terms & Conditions ». |

**Recommandation :** dépôt Lampyre si les conditions Bria le permettent, sinon dépôt communautaire avec révision figée. Dans les deux cas, la phase 2 est la référence de qualité.

## 4. Phases retenues (ordre et périmètre révisés)

| Phase | Contenu | Cartes concernées | Téléchargement | Risque |
|---|---|---|---|---|
| **0** | Test spécial `check_models.py` (§8.3) avec les cas F1 à F3, A1, M1 et S1, sur le **code actuel** : sert de référence | toutes | — | nul (aucun changement de comportement) |
| **1** | Profil `12gb` + NF4 résident à la volée | 9,2–12,8 Go | inchangé (25,5 Go) | faible |
| **2** | Cache NF4 local du transformer | 8 Go et 12 Go | inchangé la 1ʳᵉ fois, puis ~4,2 Go de plus | faible |
| **3a** | Variante « hybride » : transformer NF4 communautaire + reste officiel | 8 Go et 12 Go | **~13,4 Go** | moyen |
| **3b** | Variante « NF4 complète » : text encoder NF4 en plus | 12 Go (≥ 11,5 Go réels) | **~7,4 Go** | moyen à élevé |
| 4 | Validation matérielle avec `check_models.py` sur de vraies cartes, puis changement des défauts | toutes | — | — |

## 5. Phase 1 — Profil `12gb` (RTX 3060, 3080 10/12 Go, 2080 Ti, 1080 Ti, 4070)

### 5.1. Modifications

| Fichier | Modification |
|---|---|
| [hardware.py `resolve_profile`](../backend/hardware.py#L917) | Nouveau profil `12gb` pour 9 200 < VRAM ≤ 12 800 Mo ; accepter `"12gb"` comme valeur forcée. |
| [hardware.py `resolve_transformer_weight_format`](../backend/hardware.py#L142) | Pour `profile in ("8gb", "12gb")` avec bitsandbytes : `nf4`. Sinon `int8_wo` (torchao), sinon `fp8_storage`. |
| [hardware.py `resolve_small_vram_tuning`](../backend/hardware.py#L173) | Accepter `12gb`, borne relevée à 12 800 Mo. Placement `resident` si NF4 et `profile in ("8gb", "12gb")`. `text_encoder_image_size=768`, `qwen_resident_vram_mb=6000` (borné dynamiquement par le plafond, [`_qwen_residency_budget_mb`](../backend/engine.py#L917)). |
| [config.py](../backend/config.py#L137) | Ajouter `"12gb"` aux valeurs valides de `vram_profile`. |
| [index.html](../frontend/index.html#L453), `i18n.js` | Option « 12 Go VRAM (NF4 résident) » ; libellé de la case à cocher : « Optimisations dédiées aux cartes 6/8/12 Go ». |
| [engine.py](../backend/engine.py#L874) | Libellé OOM « profil 6/8 Go » remplacé par « profil petites cartes ». |

Points **sans modification** (vérifiés) :
- `resolve_max_edit_side` → 1 024 (identique à `high`) ;
- `select_cuda_dtype` → identique (BF16 sur Ampere et plus récent, FP16 avant) ;
- `_configure_vram_fraction` → branche par défaut (90 %, identique à `high`) ;
- VAE résident (`profile != "6gb"`) ;
- [upscaling.py](../backend/upscaling.py#L780) : le seuil de 12 000 Mo est inchangé, et le comportement du VAE de l'agrandisseur reste identique pour une même VRAM ;
- dimensionnement du NF4 résident au chargement ([engine.py](../backend/engine.py#L1431)), qui s'applique tel quel.

### 5.2. Budget VRAM (12 Go)

| Poste | Mo |
|---|---|
| Transformer NF4 résident | 4 150 |
| VAE résident | 320 |
| Activations DiT à 1 024 px | 1 359 |
| Marge de fragmentation | 1 300 |
| **Total** | **≈ 7 130** |
| Plafond 12 Go (90 %) | ≈ 10 600 |
| Plafond 10 Go | ≈ 8 800 |

Le reste du budget sert aux couches Qwen3-VL résidentes (bornées dynamiquement).

### 5.3. Régressions possibles et garde-fous

| Régression | Gravité | Garde-fou |
|---|---|---|
| **Qualité :** les cartes de 9,2 à 12,8 Go passent du BF16 natif au NF4 | moyenne | Défaut `auto` → NF4 seulement **après** validation qualité (§8.2). Retour possible : `transformer_weight_format=native` (garde le tuning, en streaming) ou `small_vram_optimizations=off` (comportement actuel, strictement identique). |
| Assistant Molmo (`device_map="auto"`, [engine.py](../backend/engine.py#L2368)) : 4,2 Go de VRAM en moins, donc plus de couches Molmo sur CPU | faible | Avant `_load_molmo_encoder`, renvoyer le transformer NF4 sur CPU (`transformer.to("cpu")`, supporté par bitsandbytes 0.51), puis le remettre sur CUDA à la retouche suivante. |
| Aller-retour avec l'agrandisseur : FIBO est déchargé puis rechargé ([upscaling.py](../backend/upscaling.py#L979)), donc requantifié | faible | Déjà le cas en 8 Go ; mesurer. La phase 2 supprime la requantification. |
| Un utilisateur qui forçait `vram_profile=8gb` sur une carte 12 Go obtient maintenant le tuning (borne relevée) | faible (souhaité) | À signaler dans le changelog. |
| RAM épinglée en plus (épinglage Qwen sur PinBudget) | faible | Déjà borné par `resolve_pinning_budget` selon la RAM libre. |

### 5.4. Tests (dans [tests/test_small_vram_tuning.py](../tests/test_small_vram_tuning.py))

- `resolve_profile` : 12 288 → `12gb` ; 10 240 → `12gb` ; 9 000 → `8gb` ; 16 384 → `high` ; valeur forcée `"12gb"` acceptée.
- `resolve_small_vram_tuning(profile="12gb", total_vram_mb=12288, bnb_available=True)` → `nf4` et `resident` ; sans bitsandbytes ni torchao → `fp8_storage` en `stream`.
- `resolve_transformer_weight_format("auto", profile="12gb", bnb_available=True)` → `nf4`.
- Le test existant `("high", 12288) → None` **reste valide** (appel explicite avec `profile="high"`) et protège le comportement ≥ 12,8 Go.
- `normalize_settings({"vram_profile": "12gb"})` conserve la valeur.

## 6. Phases 2 et 3 — Poids NF4 sur disque

### 6.1. Phase 2 — Cache NF4 local du transformer (source officielle)

1. Après un chargement NF4 réussi (profils `8gb` et `12gb`), lancer `pipe.transformer.save_pretrained(<DATA_DIR>/models/cache/Fibo-2.0-edit-turbo-nf4/transformer)`. La sérialisation 4 bits est supportée (`is_serializable`, bitsandbytes ≥ 0.41.3). On sauvegarde **avant** l'installation des hooks, et une seule fois.
2. Ajouter un manifeste `lampyre_nf4.json` : versions de bitsandbytes et diffusers, `sha` du dépôt officiel et `bnb_4bit_compute_dtype` utilisé. Le cache est invalidé dès qu'une valeur change.
3. Aux chargements suivants :
   - charger d'abord `BriaFibo2Transformer2DModel.from_pretrained(cache)`, qui va directement sur CUDA comme aujourd'hui ;
   - puis le pipeline officiel avec `transformer=<module>` et sans `quantization_config` ;
   - appeler ensuite la réécriture de `compute_dtype` (§6.4), puis `_align_quantized_timestep_embedder`.
4. Le **text encoder n'est pas mis en cache en NF4** dans cette phase, pour éviter d'impacter l'assistant et le 8 Go (B2).
5. L'option « Libérer l'espace BF16 du transformer (16 Go) » est reportée après la phase 4. Elle supprimerait les formats `native` et `fp8_storage`, ainsi que le profil `high`.

**Régressions :** +4,2 Go sur le disque et une écriture unique au premier chargement. Garde-fous : un échec d'écriture est ignoré (log `[CACHE NF4]`), et un cache invalide ou corrompu est supprimé et reconstruit.

### 6.2. Phase 3a — Variante hybride (~13,4 Go)

| Source | Fichiers | Taille |
|---|---|---|
| Officielle `briaai/Fibo-2.0-edit-turbo` (jeton, licence acceptée) | `model_index.json`, `text_encoder/*`, `vae/*`, `processor/*`, `scheduler/*`, `fonts/*` | 9,23 Go |
| Communautaire `userisnotavailable/Fibo-2.0-edit-turbo-6GB-VRAM`, révision figée `84cda8e64f5b190f10d22f4f7be663cd43074eb1` | `nf4/transformer/*`, remis à plat dans `transformer/` | 4,20 Go |
| **Total** | | **≈ 13,4 Go** |

Modifications :
1. **Réglage `model_variant`** : `official_bf16` (défaut) ou `hybrid_nf4`. Il n'est proposé que si le profil vaut `8gb` ou `12gb`, que bitsandbytes est présent et que `small_vram_optimizations` est actif (B4, B5).
2. **Dossier du modèle par variante** (`Fibo-2.0-edit-turbo-hybrid-nf4`). La constante `MODELS_DIR` devient une fonction `models_dir(variant)`. Ses usages à adapter sont les suivants :
   - [`_ensure_valid_model_index`](../backend/engine.py#L675) ;
   - [`is_model_downloaded`](../backend/engine.py#L705) ;
   - [`download_model`](../backend/engine.py#L719) ;
   - le chargement ([engine.py](../backend/engine.py#L1575)) ;
   - `checkpoint_dir` du LowVRAMManager ([engine.py](../backend/engine.py#L1566)) ;
   - [`_get_local_fonts`](../backend/engine.py#L1896).

   Le test [test_upscaling.py](../tests/test_upscaling.py) référence `MODELS_DIR` : il faut conserver un alias rétrocompatible.
3. **Téléchargement :**
   - deux `snapshot_download` avec `allow_patterns`, `revision` figée pour le dépôt communautaire et `max_workers=2` ;
   - même désactivation de `hf_xet` que pour l'agrandisseur ([upscaling.py](../backend/upscaling.py#L675)) ;
   - les fichiers `nf4/transformer/*` sont déplacés vers `transformer/` ;
   - vérification des tailles attendues (B6).
4. **Chargement :**
   - aucune `quantization_config` (`config.json` du transformer en contient déjà une) ;
   - tuning forcé `nf4`/`resident` (B4) ;
   - réécriture de `compute_dtype` (§6.4).
5. **Comportement identique** pour le text encoder (BF16, streamer de couches, assistant), le VAE et les polices : seul le transformer change.

### 6.3. Phase 3b — Variante NF4 complète (~7,4 Go)

On ajoute `nf4/text_encoder/*` (2,87 Go) à la place du `text_encoder/*` officiel (8,88 Go).

- **Réservée au profil `12gb` avec une VRAM réelle ≥ 11 500 Mo.** Budget, avec tout résident : 4 150 + 2 741 + 320 + 1 359 + 1 300 ≈ 9 870 Mo, pour un plafond d'environ 10 600 Mo.
- **Chargement séquentiel** (B1) : text encoder NF4, transformer NF4, puis pipeline avec composants fournis.
- **Assistant de prompt** (B2) : pas de streamer, `residency_ctx` neutre. Le text encoder étant résident sur CUDA, la génération fonctionne : les poids de sortie sont partagés avec les embeddings (`tie_word_embeddings=true`), donc `lm_head` est présent. La **qualité des prompts générés en NF4 est à valider** (§8.2).
- **8 Go : pas avant la phase 4.** Il faudrait échanger le transformer et le text encoder par retouche (environ 7 Go de transferts). Ce n'est pas plus rapide que le streaming BF16 actuel du text encoder (8,3 Go), et cela ajoute un risque d'OOM pendant l'assistant.

### 6.4. Réécriture de `compute_dtype` (phases 2 et 3)

Le dépôt communautaire fige `bnb_4bit_compute_dtype="bfloat16"`, qui n'est pas natif sur Turing ni sur Pascal. On applique **la même règle** que la quantification à la volée actuelle ([quantization.py](../backend/low_vram/quantization.py#L86)) :
- `legacy_spec.nf4_compute_dtype` si une spec legacy est active ;
- sinon le `dtype` de chargement.

Elle s'applique à tous les `bnb.nn.Linear4bit` du transformer (et du text encoder en 3b). On appelle ensuite `_align_quantized_timestep_embedder`, qui réaligne le `t_embedder` sur le dtype du modèle. `Linear4bit.forward` recaste la sortie vers le dtype d'entrée, donc il n'y a aucun mélange de dtypes en aval.

### 6.5. Tests phases 2 et 3

- `snapshot_download` (simulé) appelé avec les bons `allow_patterns` et la révision figée ; les fichiers `nf4/transformer` sont remis à plat.
- Complétude par variante : un dossier partiel vaut `False` (B6).
- `model_variant=hybrid_nf4` en profil `high` ou `6gb`, ou sans bitsandbytes → repli sur `official_bf16`, avec un message (B4, B5).
- Réécriture de `compute_dtype` : `float16` (GTX 1660), `float32` (Pascal), `bfloat16` (Ampere), sur de faux `Linear4bit`. Le `t_embedder` est réaligné ensuite.
- Cache NF4 : invalidé si la version de bitsandbytes ou le `sha` change ; un échec d'écriture n'interrompt pas le chargement.
- `_get_local_fonts` trouve les polices dans le dossier de la variante (B3).

## 7. Configuration cible par carte

| Carte | Profil | Transformer | Text encoder | Placement | Variante disque proposée |
|---|---|---|---|---|---|
| GTX 1660, RTX 2060 (6 Go) | `6gb` | `fp8_storage` (**inchangé**) | BF16 en couches | stream | officielle (25,5 Go) — NF4 seulement après le spike B5 |
| GTX 1070 / 1070 Ti (8 Go) | `8gb` (spec Pascal) | NF4, calcul FP32 (inchangé) | BF16 en couches | résident | hybride 13,4 Go (opt-in) |
| RTX 3050 / 3060 Ti / 4060 (8 Go) | `8gb` | NF4 (inchangé) | BF16 en couches | résident | hybride 13,4 Go (opt-in) |
| RTX 3080 10 Go, 2080 Ti / 1080 Ti 11 Go | **`12gb`** | NF4 | BF16 en couches | résident | hybride 13,4 Go (opt-in) |
| **RTX 3060 / 4070 / 3080 12 Go** | **`12gb`** | NF4 | BF16 en couches, ou NF4 résident (3b) | **résident** | hybride 13,4 Go, ou complète 7,4 Go (opt-in) |
| ≥ 12,8 Go | `high` | inchangé | inchangé | inchangé | officielle |

## 8. Validation

### 8.1. Non-régression automatique

- `.\runtime\python.exe -m pytest -q` (référence : 263 tests) et `.\runtime\python.exe -m ruff check backend tests`.
- Les tests existants qui figent le comportement actuel doivent passer **sans modification** :
  - `("high", 12288) → None` dans [test_small_vram_tuning.py](../tests/test_small_vram_tuning.py#L55) ;
  - la liste des cartes non legacy (RTX 3060 / 4070) dans [test_legacy_gtx_optimizations.py](../tests/test_legacy_gtx_optimizations.py#L61) ;
  - les formats `6gb`/`8gb` dans [test_small_vram_tuning.py](../tests/test_small_vram_tuning.py#L104).

### 8.2. Validation matérielle (obligatoire avant de changer les défauts)

| Mesure | Avant | Après | Carte |
|---|---|---|---|
| Débruitage, 4 étapes, 1 024 px | `high` en streaming | `12gb` NF4 résident | RTX 3060 12 Go |
| Qualité (10 retouches de référence, SSIM et inspection) | BF16 | NF4 | RTX 3060 |
| Qualité de l'assistant de prompt | text encoder BF16 | text encoder NF4 (3b) | RTX 3060 |
| Chargement à froid, aller-retour avec l'agrandisseur | quantification à la volée | cache NF4 (phase 2) | 8 et 12 Go |
| Variante hybride : téléchargement, chargement, polices, assistant | officielle | hybride | 8 Go |
| **Spike B5** : NF4 résident ≤ 640 px sans OOM | `fp8_storage` | NF4 | GTX 1660 / RTX 2060 |

Les mesures de ce tableau sont produites par le test spécial du §8.3, lancé sur chaque carte.

### 8.3. Test spécial « vérification de chaque modèle » (`scripts/check_models.py`)

**But :** prouver, en une commande, que **chaque modèle et chaque variante** se charge, produit un résultat valide et libère la mémoire, sur la machine de l'utilisateur ou de test. Les tests unitaires actuels (simulés) ne chargent aucun vrai modèle, donc ne détectent aucune des régressions B1 à B6.

Le script reprend la structure de [check_low_vram.py](../scripts/check_low_vram.py) (argparse, lignes `[OK]`, `[ÉCHEC]`, `[IGNORÉ]`) et n'appelle que l'API publique du moteur :
- `load_model(settings=…)` / `unload_model()` ;
- `edit_image(…)` ([engine.py](../backend/engine.py#L2199)) ;
- `enhance_prompt(…)` ([engine.py](../backend/engine.py#L2628)) ;
- `describe_masked_region(…)` ([engine.py](../backend/engine.py#L2723)) ;
- `upscale_image(…)` ([engine.py](../backend/engine.py#L600)).

#### 8.3.1. Matrice des cas

| # | Modèle | Variante / format | Profil forcé (`vram_profile`) | Contrôles spécifiques |
|---|---|---|---|---|
| F1 | FIBO | officielle BF16, `native` | `high` | **référence** de qualité pour la comparaison |
| F2 | FIBO | officielle, `fp8_storage` en streaming | `6gb` | plafond de VRAM respecté |
| F3 | FIBO | officielle, NF4 à la volée, résident | `8gb` | `placement=resident` |
| F4 | FIBO | officielle, NF4 à la volée, résident | **`12gb`** (phase 1) | budget du §5.2, épinglage ≠ `on_the_fly` |
| F5 | FIBO | officielle, `int8_wo` | `8gb` | `[IGNORÉ]` si torchao est absent |
| F6 | FIBO | cache NF4 local (phase 2) : création puis rechargement | `12gb` | 2ᵉ chargement plus rapide, sortie **identique** à F4 (même graine) |
| F7 | FIBO | hybride NF4 (phase 3a) | `8gb` et `12gb` | polices trouvées (B3), complétude (B6) |
| F8 | FIBO | NF4 complète (phase 3b) | `12gb` | chargement séquentiel (B1), text encoder résident |
| F9 | FIBO | variante NF4 en profil `high`, `6gb` ou sans bitsandbytes | — | **repli** sur l'officielle avec un message, sans plantage (B4, B5) |
| A1 | Assistant Qwen3-VL (text encoder FIBO) | **pour chaque cas F1 à F8** | idem | `enhance_prompt` renvoie un texte non vide (B2) |
| M1 | Molmo2-4B | — | `12gb` avec FIBO chargé | `describe_masked_region` non vide ; FIBO toujours opérationnel ensuite |
| M2 | Molmo2-8B | — | idem | idem, `[IGNORÉ]` avec `--quick` |
| S1 | Kandinsky ImageSR 2.0 | — | profil du cas FIBO précédent | `upscale_image(×2)` correct, puis **rechargement de FIBO** (aller-retour [upscaling.py](../backend/upscaling.py#L979)) et une retouche OK |

Un cas est `[IGNORÉ]`, avec sa raison, si le modèle n'est pas téléchargé (sauf avec `--download`), si une dépendance manque, si la carte est trop petite pour ce cas, ou si la phase correspondante n'est pas encore implémentée. Le test peut donc être ajouté **dès la phase 1** et s'enrichit au fil des phases.

#### 8.3.2. Contrôles faits pour chaque cas FIBO

1. **Chargement :** aucune exception ; état attendu des attributs `_transformer_weight_format_applied`, `_transformer_placement_applied`, `_transformer_pin_mode_applied`, `offload_mode` et `loaded_dtype`.
2. **Retouche :**
   - entrée **synthétique générée par le script** (dégradés, formes et texte, en 512 et 768 px), sans fichier image à versionner ;
   - masque rectangulaire, prompt fixe, `seed=42`, `steps=4`.
3. **Validité de la sortie :**
   - même taille que l'entrée ;
   - **aucun NaN** et image non noire (moyenne > 5 sur 255) ;
   - la zone masquée a changé (écart absolu moyen > seuil) ;
   - la zone hors masque est préservée (écart ≤ seuil).
4. **Qualité par rapport à F1** (si F1 a été exécuté sur la même machine) : SSIM simplifié en numpy, sans nouvelle dépendance.
   - seuil ≥ 0,90 pour `fp8_storage` et `int8_wo` ;
   - seuil ≥ 0,85 pour NF4 ;
   - F6 identique à F4.

   Les références sont stockées dans `data/tests/references/` (non versionné).
5. **Mesures :**
   - temps de chargement ;
   - temps par étape (le chronométrage `callback_on_step_end` existe déjà, [engine.py](../backend/engine.py#L2091)) ;
   - pic de VRAM (`torch.cuda.max_memory_allocated`) et pic de RAM ([`query_system_ram_mb`](../backend/low_vram/profiler.py#L69)).
6. **Libération :** après `unload_model()`, la VRAM allouée par le processus revient à moins de 300 Mo au-dessus de son niveau initial. Cela détecte les fuites entre deux cas et lors de l'aller-retour avec l'agrandisseur.

#### 8.3.3. Simulation des petites cartes sur une grosse carte

Pour lancer toute la matrice sur une seule machine puissante (par exemple la RTX 5090 de développement), ajouter une **variable d'environnement réservée aux tests**, absente de l'UI :
- `LAMPYRE_SIMULATE_VRAM_MB=6144|8192|12288` :
  - [`query_vram_mb`](../backend/hardware.py#L896) renvoie `total = simulé` et `libre = max(0, simulé − utilisé)` ;
  - `_configure_vram_fraction` convertit le plafond en fraction de la **VRAM réelle** (`cap_mb / total_réel`), sinon la fraction serait fausse.
- `LAMPYRE_SIMULATE_GPU_NAME="NVIDIA GeForce GTX 1660"` (ou 1070 Ti) : déclenche la spec legacy via [`resolve_legacy_gtx_spec`](../backend/hardware.py#L590), donc les dtypes et réglages de ces cartes.

**Limites, à écrire dans le rapport :** la simulation reproduit la **mémoire**, les **réglages** et les **chemins de code**. Elle ne reproduit ni la vitesse de calcul, ni le PCIe, ni l'absence de BF16 sur Turing et Pascal. Les mesures de vitesse et le spike B5 doivent donc être faits sur de **vraies** cartes (§8.2).

#### 8.3.4. Utilisation

```powershell
# Matrice complète (modèles présents uniquement), environ 45 à 90 min
.\runtime\python.exe scripts\check_models.py

# Rapide : FIBO en 512 px avec 1 étape + assistant Qwen, sans Molmo 8B, environ 10 à 20 min
.\runtime\python.exe scripts\check_models.py --quick

# Sous-ensemble
.\runtime\python.exe scripts\check_models.py --cases F3,F4,A1,S1 --simulate-vram 12288

# Petites cartes simulées sur une grosse carte
.\runtime\python.exe scripts\check_models.py --simulate-vram 8192 --simulate-gpu "NVIDIA GeForce GTX 1070 Ti"
```

- **Rapport :** `data/tests/check_models_<date>.json` et `.md` : carte, pilote, versions (torch, diffusers, transformers, bitsandbytes), RAM, lien PCIe ([`query_pcie_link`](../backend/hardware.py#L780)) et, pour chaque cas, statut, mesures et raison d'un `[IGNORÉ]`. Ce rapport est à joindre aux validations du §8.2.
- **Code de sortie :** `0` si aucun `[ÉCHEC]`, `1` sinon.
- **Un cas qui échoue n'arrête pas les suivants** : `unload_model()`, `gc.collect()` et `torch.cuda.empty_cache()` sont appelés dans un `finally`.

#### 8.3.5. Intégration aux tests

- `tests/test_model_smoke.py` : enveloppe `unittest` qui lance `--quick` (un `subTest` par cas). Elle est **ignorée par défaut** (`skipUnless(os.environ.get("LAMPYRE_MODEL_SMOKE") == "1")`, plus CUDA disponible). La suite normale de 263 tests reste donc rapide et sans GPU.
- Activation :

  ```powershell
  $env:LAMPYRE_MODEL_SMOKE = "1"
  .\runtime\python.exe -m pytest tests\test_model_smoke.py -q
  ```

- Les **parties pures** du script sont testées dans la suite normale, sans GPU (`tests/test_check_models.py`) :
  - génération de l'image synthétique (déterministe) ;
  - métriques (NaN, image noire, SSIM numpy, zone masquée et hors masque) ;
  - construction de la matrice et règles `[IGNORÉ]` ;
  - conversion du plafond VRAM simulé en fraction réelle.
- **Quand le lancer :** avant de changer un réglage par défaut (§8.2), après une mise à jour de torch, diffusers, transformers ou bitsandbytes, et avant chaque version qui touche au chargement des modèles.

## 9. Pistes écartées (rappel, vérifié)

- **Calcul FP32 généralisé sur Pascal :** PyTorch fait déjà ses GEMM FP16 avec accumulation FP32 (`cublasGemmEx`, `CUBLAS_COMPUTE_32F`). Le bénéfice n'est pas démontré et la mémoire doublerait.
- **Option « Rapide » 2–3 étapes :** elle existe déjà ([index.html](../frontend/index.html#L655), de 2 à 12 étapes).
- **LoRA IDM 1 ou 2 étapes :** évaluation non finalisée, qualité insuffisante en 1 étape.
- **Fichiers INT8 ConvRot et GGUF (ComfyUI) :** mise en page incompatible avec diffusers, aucun chargement `from_single_file` pour cette classe.
- **Conseil « Sysmem Fallback » NVIDIA :** déjà couvert par [`_configure_vram_fraction`](../backend/engine.py#L760). Une note dans le README suffit.

## 10. Risques résiduels

| Risque | Mitigation |
|---|---|
| Licence CC BY-NC 4.0 ; le dépôt communautaire n'est pas verrouillé | Les fichiers officiels (polices, text encoder, VAE) exigent toujours le jeton et la licence Bria acceptée. Variantes en opt-in, licence affichée. |
| Dépôt communautaire modifié ou supprimé (0 téléchargement à ce jour) | Révision figée, vérification des tailles et SHA256, repli sur la variante officielle. |
| Qualité NF4 | Défauts inchangés tant que §8.2 n'est pas validé ; retour arrière par réglage. |
| Pascal + bitsandbytes sous Windows | Torch 2.6.0 cu124 installé par [Lancer_Lampyre.bat](../Lancer_Lampyre.bat#L56) hors Blackwell, avec un wheel bitsandbytes incluant sm_60. Repli `fp8_storage` déjà en place si bitsandbytes échoue. |

## 11. Fichiers impactés

- [backend/hardware.py](../backend/hardware.py) : profil `12gb`, format, tuning.
- [backend/config.py](../backend/config.py) : `vram_profile=12gb`, `model_variant`.
- [backend/engine.py](../backend/engine.py) : dossier par variante, téléchargement filtré, chargement séquentiel, cache NF4, `compute_dtype`, `_ensure_text_encoder_on`, libération VRAM avant Molmo, libellés.
- [backend/low_vram/quantization.py](../backend/low_vram/quantization.py) : helper `set_bnb_compute_dtype`.
- [frontend/index.html](../frontend/index.html), `settings.js`, `i18n.js` : profil 12 Go, variante, licence.
- [README.md](../README.md) : espace disque par variante, note sur le Sysmem Fallback.
- [tests/test_small_vram_tuning.py](../tests/test_small_vram_tuning.py) : tests §5.4 et §6.5.
- `scripts/check_models.py` (nouveau) : test spécial du §8.3, structuré comme [check_low_vram.py](../scripts/check_low_vram.py).
- `tests/test_model_smoke.py` (nouveau, ignoré sans `LAMPYRE_MODEL_SMOKE=1`) et `tests/test_check_models.py` (nouveau, parties pures, sans GPU).
- [backend/hardware.py](../backend/hardware.py) et [backend/engine.py](../backend/engine.py) : lecture de `LAMPYRE_SIMULATE_VRAM_MB` et `LAMPYRE_SIMULATE_GPU_NAME`, réservées aux tests (§8.3.3).

## 12. État de l'implémentation et résultats mesurés

### 12.1. Implémenté

| Phase | Implémentation |
|---|---|
| 0 | [scripts/check_models.py](../scripts/check_models.py) (16 cas), [tests/test_check_models.py](../tests/test_check_models.py), [tests/test_model_smoke.py](../tests/test_model_smoke.py) ; simulation `LAMPYRE_SIMULATE_VRAM_MB`, `LAMPYRE_SIMULATE_VRAM_IGNORE_MB`, `LAMPYRE_SIMULATE_GPU_NAME`, `LAMPYRE_SIMULATE_COMPUTE_CAPABILITY` dans [hardware.py](../backend/hardware.py) |
| 1 | Profil `12gb` (9,2–12,8 Go) : NF4 résident, VLM 768 px, budget Qwen 6 000 Mo ; UI, config, i18n |
| 2 | Cache NF4 local du transformer ([model_variants.py](../backend/model_variants.py)) : manifeste versions et empreinte des shards, écriture atomique, réglage `transformer_nf4_cache` |
| 3a / 3b | Réglage `model_variant` (`official`, `hybrid_nf4`, `full_nf4`) : assemblage par liens durs depuis le modèle officiel local, téléchargement communautaire à révision figée et tailles vérifiées, éligibilité et replis (B4, B5), chargement séquentiel des composants NF4 (B1), polices officielles (B3), réécriture de `compute_dtype` (§6.4) |

### 12.2. Défauts découverts par le test réel et corrigés

| Défaut | Cause | Correction |
|---|---|---|
| OOM de l'assistant Qwen3-VL après une retouche (8 Go FP8, 12 Go NF4, GTX simulées) | Logits calculés pour toute la séquence ; marge de résidence Qwen de 700 Mo trop faible | `logits_to_keep=1` au premier passage ; marge portée à 1 500 Mo (`QWEN_RESIDENCY_HEADROOM_MB`) |
| OOM au chargement de `full_nf4` (allocation de 3,79 Gio) | Préchauffage de l'allocateur (diffusers et transformers) du transformer et du text encoder cumulés | Chargement composant par composant avec vidage du cache entre les deux |
| `No module named 'triton'` (text encoder NF4, Molmo2) | transformers 5.27 active par défaut les noyaux du Hub (`liger-kernels`) | `USE_HUB_KERNELS=NO` si Triton est absent |
| Molmo2 inutilisable (`Unexpected keyword argument image_use_col_tokens`) | Code distant du dépôt incompatible avec transformers 5.27 (défaut préexistant) | Implémentation native `Molmo2ForConditionalGeneration` (`use_kernels=False`) |
| Molmo2 en OOM ou plantage par manque de dossier de déport | `device_map="auto"` ignorait le plafond de l'allocateur Lampyre ; matrice de sortie FP32 (2,32 Gio pour le 8B) rechargée à chaque passe | `max_memory` borné par le plafond moins cette matrice, `offload_folder` |
| Molmo2-8B renvoie « !!!! » | Débordement FP16 (logits NaN) (défaut préexistant) | BF16 dès que la carte le supporte |

### 12.3. Résultats (RTX 5090 32 Go, 31 Go de RAM, 768 px, 4 étapes, graine 42)

| Cas | Statut | Chargement | Étapes (ms, hors 1ʳᵉ) | Pic VRAM | Qualité |
|---|---|---|---|---|---|
| F1 BF16 natif (référence) | OK | 27 s | 223–285 | 24,4 Go | — |
| F2 FP8 streaming, 6 Go | OK | 30 s | 814–829 | 3,7 Go | SSIM 0,952 |
| F3 NF4 à la volée, 8 Go | OK | 27 s | 251–300 | 5,4 Go | SSIM 0,909 |
| F4 NF4 à la volée, 12 Go | OK | 26 s | 246–300 | 9,5 Go | SSIM 0,909 |
| F5 INT8 TorchAO | IGNORÉ (torchao absent) | — | — | — | — |
| F6 Cache NF4 | OK | 28,7 s puis **8,3 s** | 245–296 | 9,6 Go | **identique à F4** (écart 0,0) |
| F7a Hybride, 8 Go | OK | 9,8 s | 240–308 | 5,6 Go | SSIM 0,910 |
| F7b Hybride, 12 Go | OK | 8,0 s | 246–297 | 9,6 Go | écart 0,03 / 255 avec F4 |
| F8 NF4 complète, 12 Go | OK | 7,4 s | 251–300 | 7,0 Go | SSIM 0,880 |
| F9a / F9b replis | OK | — | — | — | variante officielle utilisée |
| L1 GTX 1070 Ti simulée | OK | 13 s | 982–1 029 (calcul FP32) | 6,0 Go | — |
| L2 GTX 1660 simulée | OK | 39 s | 776–837 | 3,9 Go | — |
| M1 Molmo2-4B | OK | — | — | 8,1 Go | description correcte en 32 s |
| M2 Molmo2-8B | OK | — | — | 6,1 Go | description correcte en 235 s (déport disque) |
| S1 Kandinsky ×2 puis FIBO | OK | — | — | 5,2 Go | FIBO rechargé et retouche valide |

L'assistant Qwen3-VL renvoie un texte valide dans tous les cas FIBO.

**Observation (préexistante, hors périmètre) :** en profil 6 Go (F2, F9b, L2), la RAM disponible descend à quelques Mo pendant le chargement BF16 puis FP8 sur une machine de 31 Go. Le chargement réussit, mais c'est un point à traiter pour les machines de 16 Go.

**Rappel des limites :** la 5090 reproduit la mémoire et les chemins de code des petites cartes, pas leur vitesse. Les temps par étape ci-dessus ne sont pas ceux d'une RTX 3060 ou d'une GTX. La validation de vitesse du §8.2 reste à faire sur les vraies cartes.

### 12.4. Audit du 18/12 : sélection des modèles au-delà de 12 Go et cache des embeddings

| Défaut | Mesure avant | Correction | Mesure après |
|---|---|---|---|
| Cartes 12,8–20,5 Go (4060 Ti 16 Go, 4080) en profil `high` : BF16 streamé, 1 Go de VRAM utilisé sur 16 | étapes 17 032 / 4 858 / 1 411 ms, RAM libre 1 Mo | profil `16gb` : NF4 résident (FP8 résident sans bitsandbytes) | étapes 452 / 254 / 298 ms, SSIM 0,943 |
| Cartes 20,5–28 Go (3090, 4090) : placement direct dès 23 Go alors que le pipeline BF16 culmine à 24,9 Go ; échec puis streaming | 28 s perdus, étapes 7 160 / 1 633 / 1 542 ms | profil `24gb` : transformer BF16 résident, text encoder en streaming par couches | étapes 327 / 221 / 283 ms, **identique au BF16** (SSIM 1,0) |
| Cache des embeddings Qwen3-VL (tous profils 6–24 Go et GTX) : image brute encodée au lieu des copies prétraitées et masquées du pipeline ; masque absent de la clé | sortie différente de l'encodage du pipeline (SSIM 0,956) | prétraitement identique au pipeline (`image_processor.preprocess` avec masque), masque dans la clé, repli sur l'encodage du pipeline si non reproductible | sortie identique (écart 0,0) ; NF4 8/12 Go : SSIM 0,909 → **0,943** |

Le choix FP8 / NF4 pour 16 Go a été tranché par la mesure : même fidélité (0,944 / 0,943), mais le NF4 se recharge depuis son cache (pas de passage par 15 Go de BF16 en RAM) et laisse plus de VRAM à Qwen3-VL (assistant 15,8 s contre 36 s).
