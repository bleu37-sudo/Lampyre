# Docker

## Architecture du conteneur

Le `Dockerfile` est multi-stage :

1. copie de Caddy depuis `caddy:2.10-alpine` ;
2. copie de `cloudflared` depuis son image officielle ;
3. image `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` ;
4. remplacement éventuel de PyTorch selon `TORCH_CUDA_INDEX` ;
5. installation de `requirements.txt` avec les contraintes ;
6. copie du projet et démarrage par `docker_entrypoint.py`.

L'image expose 8080. Le backend écoute sur `0.0.0.0:38888` à l'intérieur du conteneur, mais aucun port hôte ne le publie : Caddy l'atteint par `127.0.0.1:38888`.

## Ce que lance `Docker.bat`

Le script Windows :

1. vérifie `docker.exe` ;
2. détecte le premier GPU avec `nvidia-smi` ;
3. choisit CUDA 12.8 pour les capacités de calcul ≥ 10, sinon 12.4 ;
4. détecte un modèle FIBO local complet dans `data\models` ;
5. charge ou crée les identifiants Caddy ;
6. arrête l'ancien conteneur ;
7. réutilise ou construit `lampyre:local` ;
8. lance le conteneur avec `--gpus all` et redémarrage automatique ;
9. attend l'écriture de `data\public-url.txt` ;
10. ouvre le Quick Tunnel dans le navigateur ;
11. garde une fenêtre DOS de supervision ouverte.

Le conteneur est nommé `lampyre` et `data\` est monté sur `/app/data`.

Fermer cette fenêtre ou appuyer sur `Ctrl+C` arrête puis supprime le conteneur.
La suppression ne touche pas à `data\`, où restent les modèles et les réglages.

## Protection HTTP

`create_docker_credentials.ps1` lit `lampyre.conf` depuis :

- `LAMPYRE_CONFIG_FILE`, si défini ;
- le dossier Documents connu de Windows ;
- `Documents`, `OneDrive\Documents` ou `Mes documents`.

Formats acceptés : JSON ou lignes `login=...` et `password=...`. Si le fichier est absent, les identifiants sont demandés et enregistrés. Le nom d'utilisateur ne doit pas contenir d'espace ni `:`, et le mot de passe doit avoir au moins 8 caractères.

Le fichier JSON temporaire `data\caddy-credentials.json` est supprimé par l'entrypoint après calcul du hash Caddy.

## Réseau

```text
Internet
  → Cloudflare Quick Tunnel
    → Caddy :8080 + HTTP Basic
      → Lampyre FastAPI :38888
```

Le port 38888 n'est pas publié. Le tunnel se connecte à Caddy en local. `docker_entrypoint.py` ne publie l'URL que lorsque Cloudflare répond déjà en HTTP 401, preuve que le point d'entrée protégé est joignable.

Cloudflare Quick Tunnel donne une URL temporaire. Il ne remplace ni une politique d'accès permanente ni Cloudflare Access pour des données sensibles.

## Persistance et mode hors ligne

Le montage `data\` conserve modèles, `config.json`, jeton HF, journaux et URL publique. Si un modèle FIBO complet est détecté, `Docker.bat` ajoute :

```text
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
```

Cela accélère et verrouille le démarrage autour des poids locaux.

## Variables de lancement

| Variable | Effet |
|---|---|
| `LAMPYRE_DOCKER_PORT` | Valeur conservée par le script, mais le parcours standard publie l'accès via Caddy/Tunnel plutôt que par un port hôte |
| `LAMPYRE_DOCKER_FORCE_BUILD=1` | Reconstruit même si l'image existe |
| `LAMPYRE_CONFIG_FILE` | Chemin explicite de `lampyre.conf` |
| `LAMPYRE_NO_PAUSE=1` | Lance le conteneur en mode détaché sans supervision, puis ferme le lanceur sans attendre |

Les variables suivantes sont injectées dans l'image : `LAMPYRE_HOST=0.0.0.0`, `LAMPYRE_PORT=38888`, `LAMPYRE_NO_BROWSER=1`, `LAMPYRE_DISABLE_SOURCE_FILTERS=1`, `LAMPYRE_IN_DOCKER=1`.

## Exploitation

```bat
docker.exe ps
docker.exe logs -f lampyre
docker.exe restart lampyre
```

Pour reconstruire l'image :

```bat
set LAMPYRE_DOCKER_FORCE_BUILD=1
Docker.bat
```

Le healthcheck interroge `/api/status`. La politique `unless-stopped` redémarre le conteneur après un échec ou un redémarrage de Docker tant que la fenêtre de supervision reste ouverte. Un arrêt volontaire depuis cette fenêtre supprime le conteneur.

## Prérequis

- Docker Desktop avec backend WSL 2 ;
- GPU NVIDIA pris en charge par Docker ;
- pilote hôte récent ;
- accès réseau à Docker Hub, PyTorch, Hugging Face et Cloudflare lors du premier lancement ;
- assez d'espace pour l'image, les paquets et les modèles.

