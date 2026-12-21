# Base de connaissances Lampyre

Cette documentation décrit le fonctionnement extrait du code source de Lampyre 3.13.5. La source de vérité pour l'embarqué Windows reste `VERSION`, tandis que `pyproject.toml` porte actuellement `3.1.2`; ce décalage de métadonnées est à corriger séparément.

## Pour commencer

- [Vue d'ensemble des fonctionnalités](fonctionnalites.md)
- [Collaboration à distance](collaboration.md)
- [Installation et exploitation](installation-et-exploitation.md)
- [Docker, Caddy et Cloudflare](docker.md)
- [Dépannage](depannage.md)

## Comprendre le projet

- [Architecture](architecture.md)
- [Pipelines image, haute résolution et mémoire](image-et-gpu.md)
- [API HTTP](api.md)
- [Configuration et variables d'environnement](configuration.md)
- [Sécurité, sessions et limites](securite.md)

## Maintenir et tester

- [Développement, validation et Release](developpement.md)

## Repères de stockage

- `runtime\` : Python portable et dépendances Windows, non versionnés ;
- `data\` : modèles, configuration, jeton HF, journaux et sorties de validation, non versionnés ;
- `backend\` : FastAPI, moteur d'inférence, mémoire, images et mises à jour ;
- `frontend\` : interface statique et état navigateur ;
- `scripts\` : diagnostics Low-VRAM, smoke tests modèles et contrôles image ;
- `tests\` : tests unitaires, contrats frontend et tests GPU optionnels.

