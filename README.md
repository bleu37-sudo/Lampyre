# Lampyre

Lampyre est une application Windows de retouche photo locale par IA. Elle combine une interface web, un backend FastAPI et des modèles locaux pour modifier une zone d'image à partir d'un masque et d'une instruction textuelle.

Version de distribution actuelle : `3.13.4` (voir [`VERSION`](VERSION)).

## Fonctionnalités

- retouche guidée par masque avec FIBO 2.0 Edit Turbo ;
- masques automatiques, semi-automatiques ou manuels ;
- pinceau, gomme, lasso, rectangle, inversion, import et export ;
- modes standard, tuiles et « Global → Tuiles haute résolution » ;
- assistant de description et d'amélioration de prompt ;
- comparaison, versions, annuler/rétablir et export PNG, JPG ou WEBP ;
- agrandissement IA ×2 ou ×4 avec Kandinsky ImageSR ;
- interface français/anglais, suivi de progression et annulation ;
- profils GPU, quantification, streaming et télémétrie VRAM ;
- fonctionnement local, service web tunnelisé ou conteneur Docker ;
- mises à jour Windows avec téléchargement et vérification SHA-256.

## Démarrage rapide sous Windows

Prérequis :

- Windows 10 ou 11 64 bits ;
- GPU NVIDIA compatible CUDA ;
- 16 Go de RAM minimum, 32 Go recommandés ;
- environ 30 Go libres pour l'installation complète ;
- un compte Hugging Face avec accès accepté au modèle `briaai/Fibo-2.0-edit-turbo` et un jeton `Read`.

1. Décompressez `lampyre.zip` dans un dossier permanent.
2. Lancez `Lancer_Lampyre.bat`.
3. Au premier lancement, laissez l'installation du Python portable, des dépendances, de Visual C++ et de PyTorch CUDA se terminer.
4. Ouvrez l'interface affichée dans la fenêtre, normalement `http://127.0.0.1:38888`.
5. Renseignez le jeton Hugging Face pour télécharger les modèles.

Les modèles, réglages, versions de configuration et journaux sont conservés dans `data\`. Le runtime portable se trouve dans `runtime\`.

## Docker

Avec Docker Desktop, WSL 2 et l'accès GPU NVIDIA :

1. lancez `Docker.bat` ;
2. saisissez les identifiants HTTP Basic lorsque le script les demande ;
3. ouvrez dans le navigateur l'URL Cloudflare Quick Tunnel affichée.

Le script construit l'image, sélectionne CUDA 12.4 ou 12.8 selon le GPU, monte `data\`, protège Lampyre avec Caddy, lance Cloudflare Tunnel et ne publie pas directement le port backend. Voir [la documentation Docker](docs/docker.md).

## Service web sans Docker

`Service_web.bat` écoute sur `127.0.0.1:38888`, désactive les filtres Host/Origin pour permettre un tunnel Cloudflare externe et active l'accès administrateur distant par code. Ne partagez l'URL qu'avec des personnes autorisées et ajoutez idéalement Cloudflare Access.

## Dépannage rapide

- aucun GPU détecté : mettre à jour le pilote NVIDIA, redémarrer Windows ;
- installation impossible : consulter `data\installation.log` ;
- erreur applicative : consulter `data\lampyre.log` ;
- CUDA out of memory : choisir un profil VRAM plus petit, réduire le format du modèle ou activer les options Low-VRAM ;
- page non ouverte : utiliser l'adresse affichée dans la console ;
- Docker : exécuter `docker.exe logs -f lampyre`.

## Développement

```bat
.\runtime\python.exe -m pytest -q
.\runtime\python.exe -m ruff check backend tests
.\runtime\python.exe scripts\check_low_vram.py --cpu
```

La CI exécute les tests sous Windows, le lint et construit les assets de Release à partir de `build.bat`.

## Base de connaissances

La documentation détaillée se trouve dans [`docs/`](docs/README.md) :

- architecture et flux de données ;
- guide utilisateur et pipelines d'image ;
- installation, exploitation et mises à jour ;
- Docker, Caddy et Cloudflare ;
- API HTTP ;
- configuration et variables d'environnement ;
- GPU, quantification, mémoire et modèles ;
- sécurité, tests, développement et dépannage.
