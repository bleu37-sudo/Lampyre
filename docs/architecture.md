# Architecture

## Vue d'ensemble

```text
Navigateur
  frontend statique
      │ fetch JSON / multipart
      ▼
FastAPI — backend/server.py
      ├─ sessions et sécurité
      ├─ file de jobs mono-GPU
      ├─ progression et approbation masque
      ├─ configuration persistante
      └─ updater
            │
            ▼
Engine — backend/engine.py
  ├─ modèle FIBO
  ├─ assistant visuel
  ├─ editing / tiling / HQ / VHR
  ├─ Kandinsky ImageSR
  └─ gestion GPU et Low-VRAM
```

## Entrée et cycle de vie

`launcher.py` crée les chemins `data\` et `runtime\`, configure l'allocateur CUDA, le cache Hugging Face et le bootstrap Low-VRAM. Il réserve le socket avant de démarrer Uvicorn afin d'éviter une course entre le serveur et l'ouverture du navigateur.

Au démarrage FastAPI :

1. le statut passe en initialisation ;
2. une tâche de fond charge le modèle FIBO ;
3. le serveur commence à répondre à `/api/status` ;
4. la vérification de mise à jour s'exécute en parallèle.

L'interface peut donc être ouverte avant que le modèle soit prêt.

## Backend

| Module | Responsabilité |
|---|---|
| `backend/server.py` | API, sessions, sécurité, jobs, progression, ressources statiques |
| `backend/engine.py` | chargement et orchestration des modèles, inference, télémétrie |
| `backend/editing.py` | choix du pipeline de retouche |
| `backend/cropping.py` | recadrage autour du masque et recollage |
| `backend/tiling.py`, `tiling_edit.py` | planification et exécution des tuiles |
| `backend/tiling_selective.py` | pipeline global puis détails HR sélectifs |
| `backend/change_mask.py` | détection de différences et propositions de masque |
| `backend/colorimetry.py` | fidélité colorimétrique |
| `backend/detail_alignment.py`, `texture_restore.py` | alignement et restitution du détail |
| `backend/upscaling.py` | Kandinsky ImageSR |
| `backend/assistant.py` | description de zone et amélioration de prompt |
| `backend/hardware.py` | GPU, architecture, VRAM, profils et diagnostic OOM |
| `backend/low_vram/` | budgets, blocs, streaming, pinning, quantification, télémétrie |
| `backend/jobs.py` | file FIFO et cycle de vie des jobs |
| `backend/sessions.py` | sessions, administration et anti-abus |
| `backend/config.py` | normalisation et sauvegarde atomique |
| `backend/updater.py` | téléchargement, SHA-256, installation et restauration |

## File de traitement

Les traitements coûteux passent tous par `_submit_job` :

- retouche ;
- agrandissement ;
- description de région ;
- amélioration de prompt.

La file limite :

- le nombre de jobs à `LAMPYRE_MAX_QUEUE`, 20 par défaut ;
- le nombre de jobs actifs par session à un.

Le verrou `_inference_lock` empêche deux inférences GPU simultanées. Un client asynchrone reçoit HTTP 202 et suit ensuite `/api/jobs/{job_id}`. Les clients qui n'envoient pas `X-Lampyre-Async: 1` attendent le résultat.

## Frontend

L'interface est statique et chargée dans cet ordre :

1. `i18n.js`
2. `api.js`
3. `media.js`
4. `versions-utils.js`
5. `history.js`
6. `versions.js`
7. `settings.js`
8. `processing.js`
9. `prompt-editor.js`
10. `app.js`

`app.js` reste sous une limite de taille contrôlée par un test de contrat. La nouvelle logique UI doit être placée dans les modules spécialisés.

## Persistance

Le backend persiste surtout `data\config.json`, le jeton HF, les modèles et les journaux. La progression, les jobs et les sessions résident en mémoire.

Les prompts, versions, blobs et historique Undo/Redo résident dans le navigateur. Ils disparaissent avec la session ou peuvent être évincés par les limites mémoire.

