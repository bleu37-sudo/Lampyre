# Lampyre

Lampyre est une application Windows de retouche photo locale par IA. Elle combine une interface web, un backend FastAPI et des modèles locaux pour modifier une zone d'image à partir d'un masque et d'une instruction textuelle.

Version de distribution actuelle : `3.13.5` (voir [`VERSION`](VERSION)).

## Confidentialité

- **Aucune censure dans la retouche** : Lampyre n'applique pas de filtre éditorial à vos images ou à vos instructions.
- **Inférence locale** : les modifications sont calculées par les modèles chargés sur votre machine ou dans votre conteneur Docker. Aucun service externe d'IA ne reçoit vos images pour générer le résultat.
- **Images non stockées par l'application** : en mode local comme dans le mode serveur/Docker, les images restent dans la mémoire du navigateur pendant la session et dans la mémoire du serveur uniquement pendant le traitement. Lampyre ne les enregistre pas automatiquement.
- **À enregistrer explicitement** : si vous voulez conserver une version, cliquez sur **Enregistrer** ou téléchargez-la. Fermer ou recharger la page peut faire disparaître les images et versions non sauvegardées.

En mode Docker ou tunnelisé, les données circulent entre votre navigateur et votre propre instance Lampyre via le réseau et, dans le parcours fourni, via Caddy/Cloudflare Tunnel. Aucun stockage d'image permanent n'est ajouté par Lampyre, mais utilisez une connexion protégée et un accès restreint.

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

## Collaboration : partager la puissance d'un PC

Une autre personne peut mettre la puissance GPU de son ordinateur à disposition, sans héberger vos images sur un service d'IA externe :

- son PC doit disposer d'une carte NVIDIA avec au moins 6 Go de VRAM ;
- elle installe Docker Desktop avec le backend WSL 2 ;
- elle lance `Docker.bat` ;
- le script fournit une URL publique protégée par un nom d'utilisateur et un mot de passe ;
- elle vous transmet cette URL et ces identifiants ;
- vous utilisez Lampyre dans votre navigateur et les traitements sont exécutés par son GPU.

Par exemple, si le PC Gamer de votre petit cousin dispose d'au moins 6 Go de VRAM :

1. il installe Docker Desktop ;
2. il récupère et décompresse le ZIP de Lampyre ;
3. il lance `Docker.bat` ;
4. Lampyre se lance dans un conteneur isolé et temporaire, ce qui limite l'impact
   sur la configuration de son PC et les traces laissées par l'utilisation ;
5. cela fournit une URL publique temporaire, protégée par le nom d'utilisateur
   et le mot de passe que le petit cousin a choisis ;
6. vous ouvrez cette URL dans votre navigateur et utilisez Lampyre presque comme si
   l'application était installée sur votre propre ordinateur, mais le traitement est
   réalisé le sien, en toute discrétion.
7. Quand il ferme la fenêtre ou arrête son PC, alors tout disparaît (sauf les fichiers lours téléchargés)

Comme dans les autres modes, Lampyre ne sauvegarde pas automatiquement les images
envoyées ni les résultats. Cliquez sur **Enregistrer** pour conserver chaque image
souhaitée avant de fermer ou de recharger la page.

Le collaborateur conserve les modèles, la configuration et les journaux techniques dans son dossier `data\`. Les images restent temporaires en mémoire pendant les traitements et ne sont pas enregistrées automatiquement : sauvegardez les résultats que vous souhaitez garder.

Partagez l'URL et les identifiants uniquement avec des personnes autorisées. Pour utiliser cette solution, vous devez faire confiance à la personne qui administre le PC et l'instance Lampyre.

## Docker

Avec Docker Desktop, WSL 2 et l'accès GPU NVIDIA :

1. lancez `Docker.bat` ;
2. saisissez les identifiants HTTP Basic lorsque le script les demande ;
3. ouvrez dans le navigateur l'URL Cloudflare Quick Tunnel affichée ;
4. gardez la fenêtre DOS ouverte pendant l'utilisation.

Fermer cette fenêtre ou appuyer sur `Ctrl+C` arrête et supprime le conteneur. Le
dossier `data\`, qui conserve les modèles, la configuration et les journaux, n'est
pas supprimé. Pour lancer le conteneur en arrière-plan sans supervision, définissez
préalablement `LAMPYRE_NO_PAUSE=1`.

Le nom d'utilisateur et le mot de passe HTTP Basic sont la **configuration locale** de
l'accès Docker. `Docker.bat` les conserve dans `Documents\lampyre.conf` (ou dans le
dossier `Documents` de OneDrive/Windows correspondant). Ce fichier contient le login
et le mot de passe en clair : gardez-le privé, ne le partagez pas et ne l'ajoutez pas
au dépôt.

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
