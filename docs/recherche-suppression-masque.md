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
4. **Colorimétrie** ([backend/colorimetry.py](../backend/colorimetry.py)) :
   avant tout recalage local, la dominante globale de la passe (balance,
   exposition) est mesurée en CIEDE2000 hors zone modifiée et retirée par un
   gain et un décalage par canal sRGB, ajustés en moindres carrés robustes
   (Tukey). Sur les sorties réelles, ce modèle bat le modèle CIELAB et le
   modèle linéaire (ΔE00 médian en validation croisée 1,23 → 0,79). Une
   correction locale vers l'original a été écartée : elle faisait réapparaître
   des sujets retirés (silhouette du cycliste, ancien chapeau). Une dérive hors
   bornes (gain > ±12 % ou > 6 ΔE00 sur une palette de contrôle) est une
   retouche voulue et n'est pas corrigée.
   **Recalage de teinte** : la dérive basse fréquence de la passe globale est
   mesurée hors du masque et interpolée à l'intérieur (pas de raccord).
   **Raccords sans contour** : le masque de changements peut ne reprendre
   qu'une partie d'une même surface (visage dont la passe globale a dérivé de
   teinte) ; chaque bord entre partie reprise et partie gardée qui traverse
   une zone lisse devient une tache. L'écart mesuré le long de ces bords est
   diffusé dans la partie reprise par un filtre guidé par les contours
   (transformée de domaine), puis retranché : un vrai contour (bord d'un
   chapeau recoloré, d'un bijou) arrête la diffusion, un écart franc
   (recoloration) n'est jamais pris pour une dérive, et les bords du masque
   peint ne sont pas touchés.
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
     l'original. La fusion choisit, par bande de fréquences et localement, le
     plus riche des deux détails : le détail FIBO ne remplace celui de la
     tuile d'entrée que là où il apporte nettement plus (×1,5). Avant ce
     choix, le détail de l'entrée était toujours jeté puis remplacé par celui,
     plafonné, de FIBO : un contenu nouveau déjà net (anneau, lettrage d'une
     banderole) ressortait plus flou que l'image générée.
6. **Détail natif** ([backend/texture_restore.py](../backend/texture_restore.py)) :
   l'agrandissement efface le détail fin (pores, poils, grain, fibres,
   contours nets) et FIBO, qui ne voit que cet agrandissement, ne le recrée
   pas. Une carte « inchangé » est calculée à la résolution de la passe
   globale : écart entre retouche et original, seuil **calibré
   automatiquement** sur la fidélité de la passe hors sélection (p90,
   plafonné au quart de `hr_diff_threshold`), changements francs dilatés, et
   garde « structure effacée » (régression locale de la différence sur la
   structure d'origine : un fil ou une mèche retirés, trop discrets pour
   l'écart brut, restent « modifiés »). Sans référence hors sélection, rien
   n'est déclaré inchangé.
   - **inchangé** : détail de l'original rendu à l'identique ; les basses
     fréquences de la retouche (teinte recalée, halo effacé) sont conservées
     par une correction calculée sur l'inchangé seul, qui ne déborde pas du
     bord d'un objet retiré ;
   - **déplacé ou déformé** ([backend/detail_alignment.py](../backend/detail_alignment.py)) :
     un sourire ou un regard changé déplace le visage de plusieurs dizaines
     de pixels ; pixel à pixel tout est « modifié » alors que sourcils, cils
     et mèches existent dans l'original. Le flux optique dense (OpenCV DIS,
     calculé sous 2048 px puis rééchantillonné) recale l'original sur la
     retouche ; le détail recalé est rendu (même composition que
     l'inchangé) là où la confiance est établie : déplacement réel (sur
     place, la carte « inchangé » a déjà tranché), aller-retour du flux
     cohérent (≤ 1–2,5 px), structure présente dans la retouche à l'échelle
     qu'elle conserve (preuve positive : un aplat ne prouve rien et reçoit
     l'emprunt), même forme et même contraste (termes de la SSIM : un objet
     retiré, un œil fermé ou un relief atténué ne sont pas défaits), même
     teinte locale à un modelé près. Mesuré sur le sourire de
     gromovataya-woman : sourcils et cils retrouvent leurs poils ; aucun
     retour de la montre, du verre, des vélos ni de la boucle d'oreille sur
     les autres cas ;
   - **modifié** (contenu nouveau, ou complément du détail suivi) :
     micro-texture empruntée à l'original intact voisin, par
     assemblage de blocs de 64 px — bloc le plus semblable alentour (même
     teinte, mêmes contours, pente d'éclairage ignorée, même niveau de
     détail, pas de pic isolé), raccords qui prolongent la texture voisine,
     rien d'ajouté sans source semblable, énergie manquante seulement et
     plafonnée pixel par pixel au niveau attendu, lui-même borné par ce que
     l'original montre à la même teinte (un aplat sombre voisin d'une trame
     sombre ne reçoit pas la trame) ;
   - **lissage demandé** (« lisse », « adoucis », « smooth », « blur »… dans
     la demande d'origine) : étape désactivée, la retouche est respectée ;
   - étape facultative : une erreur la saute (journalisée) sans annuler la
     retouche ; zones collées aux bords et petites zones gérées.
   Limite : un retrait plus fin et plus pâle que le bruit de la passe globale
   (≈ trait de 1 px à 15 niveaux) n'est pas distinguable ; le masque de
   différences ne le détecte de toute façon pas.
7. Collage limité au masque ; pixels hors masque strictement inchangés.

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
