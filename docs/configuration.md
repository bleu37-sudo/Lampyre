# Configuration

## Fichier utilisateur

`data\config.json` est écrit atomiquement. Il contient :

```json
{
  "hf_token": "...",
  "settings": {}
}
```

Les valeurs invalides ou hors bornes retombent sur les valeurs par défaut. Les anciens noms de réglages HQ sont migrés au chargement.

## Réglages principaux

| Réglage | Défaut | Description |
|---|---:|---|
| `vram_profile` | `auto` | `6gb`, `8gb`, `12gb`, `16gb`, `24gb`, `high` |
| `model_variant` | `official` | `official`, `hybrid_nf4`, `full_nf4` |
| `transformer_weight_format` | `auto` | `native`, `fp8_storage`, `int8_wo`, `nf4` |
| `transformer_placement` | `auto` | `auto`, `stream`, `resident` |
| `transformer_pinning` | `auto` | pinning du transformer |
| `prompt_encoder` | `qwen3-vl` | Qwen ou Molmo |
| `edit_mode` | `standard` | `standard`, `tiles`, `global_then_hr_tiles` |
| `native_work_mp` | `1.0` | seuil de travail natif |
| `steps` | `4` | 2 à 12 |
| `guidance_scale` | `1.0` | 0 à 20 |
| `hq_tile_side` | `0` | calcul automatique ou côté explicite |
| `hq_overlap_px` | `96` | 64, 96 ou 128 |
| `hr_auto_enabled` | `false` | active VHR selon le seuil MP |
| `hr_auto_threshold_mp` | `16.0` | seuil automatique VHR |
| `hr_global_max_side` | `1024` | plus grand côté de la passe globale |
| `color_fidelity` | `true` | correction de dominante |
| `prompt_condense` | `true` | condense un prompt long |
| `completion_sound` | `true` | son de fin de calcul |

## Réglages Low-VRAM

Parmi les valeurs principales :

- `low_vram_enabled=false` ;
- `low_vram_profile=auto` ;
- `resolution_policy=ask` ;
- `image_load_tile_policy=ask` ;
- `vram_safety_coefficient=0.85` ;
- `working_vram_mb=1536` ;
- `pinned_memory=partial` ;
- `block_streaming=true` ;
- `async_prefetch=true` ;
- `prefetch_blocks=1` ;
- `transfer_streams=1`.

`model_vram_budgets` accepte les composants `*`, `text_encoder`, `transformer`, `vae` et `optional`, avec une valeur automatique ou numérique.

## Variables serveur

| Variable | Défaut | Effet |
|---|---:|---|
| `LAMPYRE_HOST` | `127.0.0.1` | seule autre valeur acceptée : `0.0.0.0` |
| `LAMPYRE_PORT` | `38888` puis fallback | port fixe si défini |
| `LAMPYRE_NO_BROWSER` | non défini | `1` empêche l'ouverture du navigateur |
| `LAMPYRE_USER_DATA` | `data` du projet | répertoire utilisateur |
| `LAMPYRE_BUNDLE_DIR` | racine du projet | racine frontend/code |
| `LAMPYRE_DISABLE_SOURCE_FILTERS` | désactivée | permet le tunnel distant |
| `LAMPYRE_IN_DOCKER` | désactivée | signale le contexte conteneur |
| `LAMPYRE_MAX_REQUEST_BYTES` | 512 Mio | corps HTTP maximum |
| `LAMPYRE_MAX_IMAGE_PIXELS` | 64 Mpx | pixels maximum au décodage |
| `LAMPYRE_MAX_UPSCALE_PIXELS` | 67 108 864 | pixels de sortie SR |
| `LAMPYRE_MAX_QUEUE` | 20 | taille de la file |
| `LAMPYRE_MAX_SESSIONS` | 200 | sessions actives |
| `LAMPYRE_SESSION_IDLE_SECONDS` | 7200 | expiration d'inactivité |
| `LAMPYRE_ABANDONED_JOB_SECONDS` | 120 | détection d'un client silencieux |
| `LAMPYRE_ADMIN_CODE` | vide | code administrateur |
| `LAMPYRE_ADMIN_CODE_FILE` | vide | chemin affiché pour le code |
| `HF_TOKEN` | vide | token HF de l'environnement |

Le lanceur fixe aussi par défaut `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128` et `HF_HUB_DISABLE_XET=1`. Ces valeurs réduisent la fragmentation du plafond allocateur et désactivent le backend Xet pour fiabiliser les téléchargements de modèles.

## Variables de simulation

Elles servent aux scripts de validation et ne modifient pas le matériel réel :

- `LAMPYRE_SIMULATE_VRAM_MB`
- `LAMPYRE_SIMULATE_VRAM_IGNORE_MB`
- `LAMPYRE_SIMULATE_GPU_NAME`
- `LAMPYRE_SIMULATE_COMPUTE_CAPABILITY`

Elles reproduisent les choix mémoire et les chemins de code, pas la vitesse ni la bande passante PCIe.

## Version et dépendances

- Python : 3.11 exactement dans les lanceurs ;
- version projet : `VERSION` ;
- dépendances applicatives : `requirements.txt` ;
- versions applicatives figées : `constraints.txt` ;
- PyTorch CUDA : `constraints-cu124.txt` ou `constraints-cu128.txt`.

