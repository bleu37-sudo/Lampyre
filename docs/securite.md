# Sécurité, sessions et limites

## Modèle local

Le mode standard écoute uniquement sur `127.0.0.1`. Le serveur ne publie pas directement l'accès sur le réseau.

## Contrôles HTTP

Le middleware vérifie :

- l'hôte attendu ;
- l'origine des requêtes mutantes ;
- un jeton de session stocké dans un cookie `HttpOnly` ;
- `SameSite=Lax` et `Secure` en HTTPS ;
- la taille du corps HTTP ;
- la taille de l'image avant traitement complet.

Les filtres Host/Origin peuvent être désactivés pour un reverse proxy, mais pas les sessions, les rôles, les quotas ou les limites de corps.

## Sessions

Une session a un token aléatoire et un identifiant séparé. Par défaut :

- expiration après 2 h d'inactivité ;
- 200 sessions maximales ;
- 30 créations par adresse en 10 minutes ;
- éviction prioritaire des sessions inactives non administratrices.

Les sessions avec un job actif sont protégées de la purge.

## Administration

Une session locale devient administratrice. Une session distante doit fournir le code dans `data\admin_code.txt` ou `LAMPYRE_ADMIN_CODE`.

Les opérations protégées comprennent :

- sauvegarde des réglages serveur ;
- rechargement du modèle ;
- modification du token HF ;
- libération VRAM ;
- installation et redémarrage.

Après cinq essais de code incorrects, la session est bloquée dix minutes.

## Isolation des jobs

Chaque résultat, progression et annulation est lié à l'identifiant de session. Une session ne peut pas consulter ni annuler le job d'une autre.

## Limites

- corps HTTP : 512 Mio par défaut ;
- image décodée : 64 millions de pixels par défaut ;
- image ImageSR : 67 108 864 pixels par défaut ;
- file GPU : 20 jobs ;
- progression : 256 états ;
- journal mémoire : 300 lignes.

Les limites sont configurables côté processus. Un reverse proxy doit lui-même définir des limites cohérentes.

## Tunnel et Caddy

`Service_web.bat` n'ajoute pas d'authentification HTTP. L'URL doit rester privée ou être protégée par Cloudflare Access.

Le mode Docker place Caddy devant Lampyre avec HTTP Basic. Le fichier de credentials n'est copié que temporairement puis supprimé ; `lampyre.conf` reste sur la machine Windows et doit être traité comme un secret.

## Données

`data\config.json` peut contenir le token HF. Ne le partagez pas et n'ajoutez pas `data\` au contrôle de version. Les modèles téléchargés peuvent contenir plusieurs dizaines de gigaoctets et sont également exclus du dépôt.

Lampyre n'applique pas de censure éditoriale aux images ou aux instructions. L'inférence est effectuée par les modèles locaux de l'installation ou du conteneur, sans appel à un service externe d'IA.

Les images de versions et d'historique sont conservées dans la mémoire du navigateur. Pendant un traitement, le serveur les garde également en mémoire temporairement. Lampyre ne les enregistre pas automatiquement sur disque ; l'utilisateur doit télécharger ou enregistrer explicitement les versions à conserver.

En mode Docker ou tunnelisé, les images transitent sur le réseau entre le navigateur, le tunnel et l'instance Lampyre de l'utilisateur. Elles ne sont pas envoyées à un service externe pour être générées, mais l'URL publique doit rester protégée.

