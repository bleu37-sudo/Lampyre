# Suppression en très haute résolution — sans fantômes ni textes

## Constat sur l'ancienne version

Le document précédent annonçait un pipeline OpenCV « déterministe » qui
n'existait plus dans le code (aucune trace de `cv2`), et ses tests concernaient
une image synthétique. Sur l'image réelle
`tests/images/ahmetyuksek-woman-10339938.jpg` (7952×5304, sans masque peint), le
journal montrait la vraie cause des fantômes :

1. **Masque en rectangle englobant** : `_build_masks_from_raw` remplissait la
   boîte englobante de tous les changements ; le cycliste, les personnes de
   droite **et la femme au centre** tombaient dans une même zone (9 tuiles).
2. **Tuiles FIBO avec masque natif** : chaque tuile HR recevait la sélection
   comme masque ; FIBO grise alors la zone et **la réinvente** (personnes,
   textes, objets). Seules les hautes fréquences de cette invention étaient
   collées : silhouettes fantômes et écritures.
3. **Détail ajouté sans limite** : même en zone de bokeh, les tuiles
   ajoutaient du détail généré, donc les zones floues ne restaient pas floues.
4. **Prompt long et descriptif** : FIBO ne supprimait que le cycliste sur la
   plupart des graines ; les personnes assises restaient.

## Pipeline retenu

1. **Prompt reformulé** (`prompt_condense`, actif par défaut) : un prompt libre
   de plus de 20 mots est converti par Qwen3-VL (déjà chargé, ~1–3 s) en une
   instruction courte, impérative, en anglais, qui nomme chaque élément à
   retirer. Les prompts courts ou JSON sont conservés tels quels.
2. **Passe globale FIBO** à 1024 px : seule décision générative.
3. **Masque automatique** (`hr_mask_selection_auto`, case « Mode Auto » de la
   barre d'outils, actif par défaut) : profil « Équilibré » choisi sans
   attente ; ce profil est aussi celui marqué recommandé par le serveur.
   Le masque :
   - compare les images à basse fréquence (rayon ≈ côté/256) et par énergie de
     texture, ce qui ignore le simple redessin des sujets nets ;
   - exige un changement plus fort dans les zones nettes de l'original
     (le foulard redessiné n'entre plus dans le masque) ;
   - suit la forme de chaque région (fermeture + comblement des trous), sans
     rectangle englobant ;
   - s'étend dans la frange faible connexe (halo flou du sujet supprimé).
4. **Recalage de teinte** : la dérive basse fréquence de la passe globale est
   mesurée hors du masque et interpolée à l'intérieur (pas de raccord).
5. **Tuiles adaptatives** : pour chaque tuile, l'énergie de détail que la
   passe globale ne peut pas rendre est mesurée dans l'original autour de la
   zone, puis comparée à celle que le bruit seul y produirait. La signature du
   bruit (rapport bande perdue / bande la plus fine) est **calibrée
   automatiquement sur chaque image** (blocs les moins structurés d'une grille
   couvrant l'image) : aucun seuil absolu, valable du bokeh à la peau nette.
   - **zone floue** (bande ≤ ×1,3 le bruit, ou détail manquant < 0,6 niveau) :
     agrandissement fidèle + grain photographique mesuré sur l'original,
     **aucun appel FIBO** ;
   - **zone nette** : FIBO **sans masque natif** (il ne peut rien réinventer),
     prompt de restitution stricte, détails plafonnés au niveau local de
     l'original.
6. Collage limité au masque ; pixels hors masque strictement inchangés.

## Validation sur l'image réelle

Prompt utilisateur d'origine, sans masque peint, mode VHR, graines 3, 7, 11, 42 :

| Graine | Durée | Tuiles | Tuiles FIBO | Résultat |
| ---: | ---: | ---: | ---: | --- |
| 7 | 34 s | 16 | 2 | cycliste + personnes retirés |
| 11 | 28 s | 21 | 1 | cycliste + personnes + vélo droit retirés |
| 42 | 31 s | 21 | 1 | cycliste + personnes retirés |
| 3 | 22 s | 21 | 0 | cycliste + personnes retirés |

- tête, foulard, jambes, bocal, gobelet, premier plan : 0 pixel modifié ;
  bord du torse : ≤ 9 niveaux sur < 1 % des pixels (fondu) ;
- aucun texte, aucune silhouette fantôme, bokeh conservé avec son grain.

Limite connue : la passe globale reste générative ; selon la graine, FIBO peut
aussi retirer un élément voisin non demandé (vélo sans cycliste à droite).

## Deuxième image : suppression des vélos (zone nette)

Image `tests/images/wal_172619-shopping-street-7924559.jpg` (4288×2848), prompt
« Supprimer les vélos. », sans masque peint.

Problèmes trouvés puis corrigés :

1. **Halo flou autour des personnes voisines** : la dilatation du masque et le
   fondu remplaçaient le bord net des promeneurs par la passe globale agrandie
   (×4,2), donc floue. Désormais un pixel net resté identique dans la passe
   globale est exclu de la sélection, et l'alpha est pondéré par l'ampleur
   réelle du changement (`change_weight_map`).
2. **Zone retouchée molle à côté de sujets nets** : un simple agrandissement ×4
   ne suffit pas au premier plan. Nouvelle **passe locale** : chaque groupe net
   de la sélection, s'il est assez petit pour gagner au moins ×1,8 en
   résolution, est retouché de nouveau par FIBO sur l'original recadré, avec la
   même consigne et **sans masque natif** (un masque grisé faisait réapparaître
   le vélo). Le résultat est rejeté si l'objet retiré réapparaît (> 35 % de la
   zone retirée restée proche de l'original) ou si l'écart médian avec la
   décision globale dépasse 18 niveaux.
3. **Correction de teinte** : une dérive franche hors sélection (> 24 niveaux)
   est désormais considérée comme une retouche voulue et n'est plus annulée.

Résultats (graines 3, 7, 11, 42) : les deux vélos sont retirés à chaque fois ;
~20 s par rendu ; aucune tuile de détail FIBO nécessaire (la passe locale
restitue directement la résolution native) ; 0 pixel modifié hors de la zone
des vélos. L'image de la femme est inchangée par ces ajouts (zone trop grande
pour la passe locale, qui ne se déclenche pas).
