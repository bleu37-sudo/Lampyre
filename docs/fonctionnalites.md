# Fonctionnalités

## Retouche par masque

L'utilisateur importe une image JPG, PNG ou WEBP, peint une sélection et écrit l'opération attendue. FIBO 2.0 Edit Turbo est appliqué uniquement sur le recadrage ou les tuiles nécessaires.

Trois stratégies de masque existent :

- **AUTO** : la sélection peinte est ignorée, puis Lampyre choisit automatiquement un masque de différences ;
- **Semi-auto** : plusieurs masques candidats sont proposés avant la passe haute résolution ;
- **Manuel** : la retouche reste limitée au masque peint.

Les outils comprennent le pinceau, la gomme, le lasso polygonal, le rectangle, l'inversion, l'effacement, l'import, l'export du masque, l'annulation et le rétablissement.

## Grandes images

Au-delà du seuil de travail, l'import peut demander un choix :

- redimensionner l'image sur une base 1 MP alignée sur 16 px ;
- conserver la résolution native et travailler en tuiles.

Trois modes d'édition sont disponibles :

| Mode | Usage |
|---|---|
| `standard` | Passe normale sur le crop utile |
| `tiles` | Retouche par tuiles chevauchantes |
| `global_then_hr_tiles` | Passe globale, masque de différences, puis restauration sélective du détail HR |

Le mode global puis HR est destiné aux images très grandes. Il conserve l'original hors sélection, sélectionne seulement les tuiles réellement modifiées et peut utiliser des traitements déterministes dans les zones floues sans invoquer FIBO.

Voir [Pipelines image et GPU](image-et-gpu.md).

## Assistant de prompt

L'interface peut :

- décrire la zone masquée ;
- reformuler un prompt long en consigne plus courte ;
- aider à remplacer, supprimer, recolorer ou modifier lumière et texture ;
- afficher et reformater un prompt JSON ;
- mémoriser les derniers prompts dans le navigateur.

Les encodeurs proposés par la configuration sont Qwen3-VL, Molmo2-4B et Molmo2-8B. La sélection d'un modèle à grande empreinte mémoire peut nécessiter un rechargement.

## Versions et comparaison

Chaque rendu peut devenir une version distincte. L'interface permet :

- de choisir la version de référence ;
- d'afficher avant/après ;
- d'activer ou supprimer une version ;
- de télécharger la version active ;
- d'exporter en PNG, JPEG ou WEBP.

Les limites navigateur sont de 20 versions pour environ 256 Mio et 20 états d'annulation pour environ 192 Mio. Les blobs les plus anciens sont révoqués lors de l'éviction. Il ne s'agit pas d'un historique serveur persistant.

## Agrandissement

Kandinsky ImageSR accepte les facteurs ×2 et ×4. Le modèle est téléchargé au premier usage si nécessaire. Le moteur limite séparément le nombre de pixels d'agrandissement avec `LAMPYRE_MAX_UPSCALE_PIXELS`.

## Interface

- français et anglais ;
- glisser-déposer, sélection de fichier et collage presse-papiers ;
- zoom, ajustement à l'écran et déplacement ;
- progression générale, progression par tuiles et position dans la file ;
- journal de traitement et télémétrie ;
- son optionnel de fin de traitement ;
- dialogues accessibles et raccourcis clavier pour annuler/rétablir.

## Multi-session

Chaque navigateur obtient sa propre session et ne voit pas la progression ou les résultats d'un autre visiteur. Les requêtes GPU sont toutefois sérialisées : un seul job s'exécute à la fois et les autres attendent dans une file bornée.

## Mise à jour

Le backend vérifie les GitHub Releases au démarrage. L'interface distingue l'installation du redémarrage. La mise à jour :

- privilégie la dernière Release puis utilise `VERSION` de la branche en repli ;
- vérifie le SHA-256 ;
- refuse une archive trop grande ou des chemins d'archive dangereux ;
- installe avec sauvegarde et manifeste ;
- conserve `data\` et `runtime\`.

