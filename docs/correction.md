# Lampyre — Plan d'évolution et de correction

> Audit réalisé sur la version 1.3.1 (commit `42925fa`), puis vérifié point par point dans le code.
> État de base : 24/24 tests unitaires (`tests/test_hq.py`) passent.
> Environnement constaté : torch 2.7.1+cu128, transformers 5.27.0, diffusers 0.43.0, fastapi 0.166.0, `pip check` OK.

Légende de priorité : **P0** risque de casse / corruption, **P1** bug visible utilisateur, **P2** robustesse / sécurité, **P3** confort / dette.
La colonne « Atteignable via l'UI » indique si le bug se produit en usage normal (un seul onglet) ou seulement par appel direct de l'API / plusieurs onglets.

---

## Phase 1 — Corrections prioritaires (P0)

| # | Composant | Problème (vérifié) | Atteignable via l'UI | Correction proposée |
|---|-----------|--------------------|----------------------|---------------------|
| 1.1 | `Lancer_Lampyre.bat` | Les dépendances (`requirements.txt`) ne sont installées que dans `:install_runtime`. Après une mise à jour automatique, le marqueur `runtime\.lampyre_ready` existe déjà → les nouvelles dépendances ne sont jamais installées. | Oui (après toute mise à jour qui modifie `requirements.txt`) | Écrire dans `.lampyre_ready` le hash de `requirements.txt` ; relancer l'étape 4/5 si le hash diffère. |
| 1.2 | `backend/updater.py` `download_and_apply` / `restart` | La mise à jour écrase `Lancer_Lampyre.bat` pendant que `cmd.exe` l'exécute. `cmd` relit le script par position d'octet après la fin de `launcher.py` → si le `.bat` a changé, exécution de lignes décalées. | Oui (si une version modifie le `.bat`) | Ne pas remplacer le `.bat` actif : `launcher.py` sort avec un code dédié (ex. 3) et le `.bat` reboucle sur `:start_app`, ou le `.bat` se recopie dans `runtime\` et s'exécute depuis la copie. |
| 1.3 | `backend/updater.py` `check()` | La version distante est lue dans `VERSION` sur la branche `main`, alors que l'archive vient de la *dernière Release*. Si `main` est en avance sur la Release, l'app installe l'ancienne archive et repropose la mise à jour en boucle. | Oui (dès que `VERSION` est poussé avant la publication de la Release) | Lire la version depuis `tag_name` de la Release ; ne garder la lecture de `VERSION` sur `main` qu'en repli quand aucune Release n'existe. |

## Phase 2 — Bugs fonctionnels (P1)

### Backend
- **2.1** `server.py` `_is_auth_error` : le motif `"token"` matche aussi les erreurs de *tokenizer* (et `"401"`/`"403"` n'importe quel nombre qui les contient) → écran d'authentification affiché à tort. Tester les types d'exception `huggingface_hub` (`GatedRepoError`, `RepositoryNotFoundError`, `HfHubHTTPError` + `response.status_code`).
- **2.2** `server.py` `/api/edit` et `/api/describe-region` : le `HTTPException(409)` (« déjà en cours ») est levé dans le `try` et capturé par `except Exception` → renvoyé en **500** avec le texte « HTTPException: 409: … ». Dans `/describe-region`, une `ValueError` devient aussi un 500. Impact limité (l'UI empêche déjà les doubles clics), mais correction triviale : `except HTTPException: raise` en tête.
- **2.3** `engine.py` `edit_image` / `estimate_processing_resolution` : `int(merged_settings.get("crop_padding") ...)`, `feather_px`, `max_edit_side` sans validation. `normalize_settings` ne fait que migrer les anciennes clés, et `/api/settings` enregistre n'importe quelle valeur → une valeur invalide dans `data/config.json` fait échouer **toutes** les retouches (400). Valider/borner les réglages dans `normalize_settings` (types + bornes, repli sur `DEFAULT_SETTINGS`).
- **2.4** `engine.py` : `image.convert("RGB")` sur un PNG transparent (le canvas envoie du RGBA) jette le canal alpha → les zones transparentes deviennent noires et la transparence est perdue en sortie. Composer sur un fond explicite et réappliquer l'alpha d'origine au résultat.
- **2.5** `engine.py` `_apply_memory_optimizations` : si le streaming asynchrone échoue en cours de configuration, les hooks déjà posés (`self._custom_hooks`) et les déplacements `te.to(cpu)` ne sont pas annulés avant le repli `enable_sequential_cpu_offload()`. Retirer les hooks dans le `except` avant le repli.
- **2.6** `engine.py` `_attach_layer_offload` : la restauration des poids sur CPU est faite dans un forward-hook ; si le forward lève (ex. OOM), le hook ne s'exécute pas et les poids de la couche restent en VRAM. Encapsuler `forward` dans un `try/finally`.
- **2.7** Concurrence chargement ↔ inférence : `_init_worker` (rechargement via `/api/settings` `reload_model=true`) appelle `unload_model()` sans prendre `_inference_lock`, et `edit_image` peut lui-même appeler `load_model()` si `pipe is None` → déchargement en pleine inférence ou double chargement. L'UI l'empêche (`saveSettings` bloqué pendant `isProcessing`, `runEdit` bloqué tant que `modelReady` est faux), mais pas le serveur (deux onglets, API directe). Ajouter un verrou unique côté moteur pour `load_model`/`unload_model`/`edit_image`/`describe_masked_region`, et refuser le rechargement (409) pendant un traitement. *(Note : `flush_vram` ne fait que vider le cache CUDA ; il est sans danger pendant une inférence.)*
- **2.8** `requirements.txt` non figé (`diffusers>=0.42.0`, `transformers>=5.0.0`…) : installations non reproductibles ; une future dépendance exigeant un torch plus récent pourrait faire remplacer le torch CUDA par un torch CPU depuis PyPI. Aujourd'hui `pip check` est OK : c'est un **risque**, pas un bug constaté. Ajouter un `constraints.txt` (torch/torchvision figés sur la version CUDA installée + versions testées) passé via `-c`.

### Frontend (`frontend/index.html`)
- **2.9** `runEdit` : `outImg.onerror = resolve` → si le résultat renvoyé n'est pas une image valide, la version est quand même ajoutée (elle est poussée dans `versions` *avant* le chargement) et un toast de succès s'affiche. Rejeter la promesse et ne pousser la version qu'après `onload`.
- **2.10** `saveSettings`, `restartAfterUpdate`, `flushVramNow` : `res.ok` non vérifié (et `flushVramNow` avale toutes les erreurs). Centraliser dans un helper `api()` avec gestion d'erreur + toast.
- **2.11** `handleFile` : aucun jeton d'import ; deux fichiers choisis rapidement peuvent se croiser (le premier chargé peut écraser le second). Ajouter un compteur d'import et ignorer les chargements périmés.
- **2.12** `restoreState` (undo/redo) : chargement asynchrone de deux images sans séquencement → un undo/redo très rapide peut, en théorie, afficher un état intermédiaire. Même mécanisme de compteur de génération. (Risque faible avec des data-URL.)
- **2.13** `adjustZoom` : `fitScale` est une approximation basée sur `window.innerWidth * 0.78` / `innerHeight - 190`, et non sur la taille réelle de la zone de travail. Utiliser `getBoundingClientRect()` du conteneur (+ `ResizeObserver`).
- **2.14** Masque vide : avec un prompt, le backend retouche volontairement l'image entière ; sans prompt, il renvoie une erreur 400. Comportement à expliciter dans l'UI (avertissement/confirmation côté client avant l'envoi).

## Phase 3 — Robustesse, sécurité, performances (P2)

### Mise à jour
- **3.1** `updater.py` `check()` remet `self.downloading = False` au début : un `check()` concurrent (démarrage, autre onglet) pendant un téléchargement efface l'indicateur et autorise une seconde installation. L'UI désactive le bouton pendant le téléchargement, mais seulement après un polling de statut. Ne pas toucher à `downloading` dans `check()`.
- **3.2** Aucun contrôle d'intégrité : publier un `SHA256` avec la Release et le vérifier avant extraction ; contrôler `Content-Length` *avant* le téléchargement complet (la limite de 1 Go n'est vérifiée qu'après).
- **3.3** Mise à jour non atomique : copie fichier par fichier sans retour arrière, fichiers supprimés en amont jamais retirés, dossier de travail `.lampyre-update` créé dans le **dossier parent** de l'application (potentiellement non inscriptible). Préparer dans `data\`, sauvegarder l'ancienne version, basculer, revenir en arrière en cas d'échec, supprimer les fichiers obsolètes via un manifeste.

### Sécurité
- **3.4** API locale sans protection CSRF : les endpoints JSON sont protégés de fait (FastAPI exige `application/json` → requête préflight refusée), mais les `POST` **sans corps** (`/api/update/install`, `/api/update/restart`, `/api/flush-vram`, `/api/edit/cancel`, `/api/open-hf-browser`) peuvent être déclenchés par n'importe quelle page web qui devine le port (aléatoire, mais balayable). Vérifier `Host`/`Origin` et exiger un jeton de session généré au lancement.
- **3.5** `data/config.json` : jeton Hugging Face en clair ; `save_config` écrit directement dans le fichier (fichier tronqué/corrompu si crash, puis `load_config` ignore silencieusement l'erreur → réglages et jeton perdus). Écriture atomique (fichier temporaire + `os.replace`) ; envisager le cache `huggingface_hub` ou le gestionnaire d'identifiants Windows pour le jeton.
- **3.6** `renderTelemetry` : `c.name`, `c.device`, `c.size_mb` injectés via `innerHTML` sans échappement. Données produites par le backend local → risque faible, mais utiliser `textContent`.
- **3.7** Pas de limite de taille sur les images décodées / corps de requête (`Image.MAX_IMAGE_PIXELS`, limite côté serveur).

### Lanceur / serveur
- **3.8** `launcher.py` : boucle `while True` infinie même si le serveur n'a jamais démarré (`wait_for_server` échoue sans message). Surveiller le thread serveur, afficher l'erreur et sortir avec un code ≠ 0 (le `.bat` affiche alors son écran d'échec).
- **3.9** `data/lampyre.log` grossit sans limite → rotation (taille max + archives).
- **3.10** `status_state` muté depuis plusieurs threads sans verrou ; `/api/status` relit `config.json` sur disque à chaque polling → cache mémoire des réglages invalidé par `save_config`.

### Performances
- **3.11** Mémoire navigateur : chaque version stocke un PNG base64 pleine résolution, sans plafond (seule la suppression manuelle `deleteVersion` libère) ; l'historique garde 20 entrées × 2 PNG. Passer à des `Blob` + `URL.createObjectURL` (révoqués), plafonner par poids total.
- **3.12** HQ (`run_full_resolution_edit`) : `gc.collect()` + `empty_cache()` après chaque tuile ; `vae.enable_tiling()/enable_slicing()` rappelés à chaque tuile alors qu'ils sont déjà activés au chargement (`_apply_memory_optimizations`) ; tampons float32 sur tout le crop. Nettoyer périodiquement, configurer une seule fois, accumuler sur la zone active.
- **3.13** Images transférées en base64 dans du JSON (+33 % de volume, encodage/décodage coûteux) → `multipart/form-data` ou binaire.

## Phase 4 — Qualité du code et outillage (P3)

- **4.1** Découper `backend/engine.py` (~93 Ko) : `config.py` (réglages + validation), `hardware.py` (CUDA/VRAM), `offload.py`, `cropping.py` (masques, smart crop), `tiling.py` (HQ), `assistant.py` (Qwen/Molmo). Scinder `edit_image` (~310 lignes) et `run_full_resolution_edit` (~190 lignes).
- **4.2** Mutualiser le calcul de résolution entre `edit_image` et `estimate_processing_resolution` (logique dupliquée → l'estimation affichée peut diverger du traitement réel).
- **4.3** Supprimer le code mort : `merge_full_resolution_tiles` n'est appelé nulle part ; `data/settings.json` n'est plus référencé par le code (ancien format). Remplacer les nombreux `except Exception: pass` par des logs.
- **4.4** Nommer les constantes magiques (512 px de contexte min., grille 160, seuils VRAM 4200/5600 Mo, pas de 128, ratio 0,55).
- **4.5** Découper `frontend/index.html` (~110 Ko) en `styles.css` + modules JS (`api.js`, `canvas.js`, `history.js`, `versions.js`, `settings.js`) ; regrouper l'état global, remplacer les `onclick` inline.
- **4.6** Tests : `tests/test_server.py` (FastAPI `TestClient` + moteur factice : codes 409/400/503, verrous), `tests/test_updater.py` (comparaison de versions, zip-slip, archive incomplète, retour arrière), validation des réglages, smart crop (masque vide, masque en bord d'image, RGBA).
- **4.7** CI GitHub Actions (Windows) : tests, `ruff`, construction de `lampyre.zip` et publication en Release sur tag. **Attention :** `updater.py` utilise `lampyre.zip` sur la branche `main` comme repli quand aucune Release n'a l'asset → ne retirer `lampyre.zip` du dépôt qu'après avoir garanti une Release pour chaque version (ou supprimé ce repli).
- **4.8** `pyproject.toml` (métadonnées, config ruff/pytest), `CHANGELOG.md`, versionnage sémantique aligné tag ↔ `VERSION`.

## Phase 5 — Évolutions fonctionnelles proposées

1. **Annulation en mode standard** : aujourd'hui l'annulation (`cancelHQBtn`, `_check_cancelled`) n'existe qu'en mode HQ, entre les tuiles. L'étendre au mode multi-zones (entre les zones) et, si le pipeline le permet, entre les étapes (`callback_on_step_end`).
2. **Progression en temps réel** (SSE/WebSocket) au lieu du polling `/api/status`, et file d'attente de retouches.
3. **Persistance de session** : sauvegarde du projet (image, versions, masques) dans `data\projects` et reprise après redémarrage.
4. **Outils de masque** : sélection automatique (segmentation), lasso, remplissage, inversion, dilatation/érosion, import de masque.
5. **Historique des prompts** et préréglages.
6. **Traitement par lot** (même masque/prompt sur un dossier).
7. **Page de diagnostic** exportable (GPU, pilote, versions torch/CUDA, VRAM, logs).
8. **Accessibilité / UX** : focus visibles, dialogues au clavier (Échap, piège de focus), cartes de versions activables au clavier, suppression du `user-select: none` global.
9. **Internationalisation** FR/EN de l'interface.

---

## Points écartés lors de la vérification

- **Orientation EXIF** : non reproductible via l'UI. Le navigateur applique l'orientation EXIF en dessinant l'image dans le canvas, et c'est le PNG du canvas (sans EXIF) qui est envoyé. À ne traiter que si l'API est utilisée directement.
- **`flush_vram` pendant une inférence** : sans danger (simple `empty_cache`, le modèle n'est pas déchargé).
- **Fuites d'écouteurs d'événements / décalage des coordonnées au zoom / mojibake** : aucun problème trouvé.

## Ordonnancement suggéré

| Sprint | Contenu | Livrable |
|--------|---------|----------|
| 1 | 1.1 → 1.3, 2.1, 2.2, 2.3 + tests serveur/updater associés | 1.3.2 (correctifs) |
| 2 | 2.4 → 2.14 | 1.4.0 |
| 3 | 3.1 → 3.13 | 1.5.0 |
| 4 | 4.1 → 4.8 (refactor sans changement fonctionnel, protégé par les tests) | 1.6.0 |
| 5+ | Phase 5, par ordre de valeur utilisateur (1, 2, 4, 3, 7…) | 2.x |

Règle transverse : chaque correctif est accompagné d'un test qui échoue avant la correction.
