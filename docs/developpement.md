# Développement, tests et Release

## Environnement

Le projet exige Python 3.11. Sur une installation portable, utilisez `runtime\python.exe`. Les extras de développement sont `pytest` et `ruff`.

```bat
.\runtime\python.exe -m pytest -q
.\runtime\python.exe -m ruff check backend tests
.\runtime\python.exe -m pip check
```

## Tests unitaires et contrats

Les tests couvrent notamment :

- configuration et migration des réglages ;
- assistant et construction des prompts ;
- API, sécurité locale, sessions et file multi-session ;
- updater, SHA-256, inventaires et restauration ;
- profils GPU, anciennes GTX et petites VRAM ;
- quantification, budgets, registre, pinning et streaming ;
- résolution, tuiles et adaptateur ;
- pipeline HQ/VHR, couleur, masques et fallbacks ;
- ImageSR ;
- diagnostic OOM ;
- contrats HTML/JS du frontend.

Les tests frontend sont principalement des contrats statiques sur les sources : ils ne remplacent pas un test navigateur de bout en bout.

## Validation Low-VRAM

```bat
.\runtime\python.exe scripts\check_low_vram.py --cpu
.\runtime\python.exe scripts\check_low_vram.py --cuda
```

Le premier mode valide résolution, profils, budgets, registre, pinning, streaming et inspection du checkpoint sans modèle complet. Le second exige CUDA et vérifie les streams, événements, transferts pinned et le profiler.

## Smoke test des modèles

```bat
.\runtime\python.exe scripts\check_models.py --list
.\runtime\python.exe scripts\check_models.py --quick
.\runtime\python.exe scripts\check_models.py --cases F1,F4,S1
```

Les cas mesurent les formats natif, FP8, NF4, INT8, variantes de poids, modèles assistant, anciennes GTX simulées et ImageSR. Les résultats sont écrits dans `data\tests\check_models_<date>\`.

Le test automatique réel est désactivé par défaut. Il se lance seulement avec `LAMPYRE_MODEL_SMOKE=1` et CUDA disponible.

## Contrôle sur images réelles

Le script attend un répertoire d'images avec un manifeste `prompts.json` :

```bat
.\runtime\python.exe scripts\check_images.py --images C:\Images\cas --configs rtx5090_reelle --cases portrait1,portrait2
```

Il produit :

- résultat pleine résolution ;
- intermédiaires ;
- masques ;
- planches HTML/images ;
- `report.md` ;
- `report.json` ;
- métriques de modification, préservation et ΔE00.

`Tester_Images.bat` applique le même parcours au dossier `Downloads\Images_libres`.

## CI

`.github\workflows\ci.yml` exécute sous Windows :

1. Python 3.11 ;
2. PyTorch CPU pour les tests CI ;
3. installation des dépendances ;
4. `unittest discover` ;
5. lint Ruff.

Sur un tag `v*`, la CI :

1. vérifie le tag contre `VERSION` ;
2. lance `build.bat` ;
3. recalcule le SHA-256 ;
4. publie `lampyre.zip` et son checksum.

## Convention frontend

`frontend/app.js` doit rester petit. Ajoutez les nouvelles fonctionnalités dans un module script classique dédié, puis référencez ce module dans `frontend/index.html` et la liste autorisée du backend.

Le frontend doit :

- centraliser `fetch` dans `api.js` ;
- utiliser les jobs asynchrones pour le GPU ;
- éviter les gestionnaires inline ;
- vérifier la validité du blob image reçu ;
- préserver les identifiants et rôles ARIA.

## Avant une Release

1. mettre `VERSION` à jour ;
2. vérifier la version dans `pyproject.toml` ;
3. exécuter pytest et Ruff ;
4. exécuter les checks Low-VRAM CPU ;
5. exécuter les smoke tests GPU utiles ;
6. construire avec `build.bat` ;
7. contrôler le checksum ;
8. créer un tag `vX.Y.Z`.

