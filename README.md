# Reconnaissance des billets FCFA

Classification d'images qui reconnaît la valeur d'un billet FCFA (série BCEAO actuelle) à partir d'une photo : 500, 1000, 2000, 5000 et 10000.

Tout est dans `billets_fcfa_efficientnet.ipynb`.

## Résultat

**94,7 % d'accuracy** sur le jeu de test (38 images). C'est encourageant, mais l'échantillon est petit : il n'y a qu'une seule image de 10000 en test.

## Structure

```
dataset/        # un sous-dossier par coupure (500, 1000, ...)
modeles/        # modèles sauvegardés + labels.txt
```

## Utilisation

```bash
pip install tensorflow scikit-learn matplotlib seaborn pillow
```

Exécuter le notebook, puis :

```python
predire_billet("photo.jpg")   # renvoie "inconnu" si confiance < 0,6
```

Les classes dans `labels.txt` sont triées par ordre alphabétique (`1000, 10000, 2000, 500, 5000`), car c'est l'ordre utilisé par Keras.

## Choix techniques

**Données.** Le jeu ne compte que 236 images, avec un fort déséquilibre (9 billets de 10000 contre 72 de 2000). Les classes sont donc pondérées, et le découpage est 70 / 15 / 15 pour garder un vrai jeu de test.

**EfficientNetB0 pré-entraîné.** Avec si peu d'images, entraîner un modèle de zéro n'était pas envisageable. B0 est léger, limite le surapprentissage et pourra tourner sur mobile. Il normalise lui-même les pixels.

**Augmentation.** Rotation légère, zoom, translation, contraste et luminosité, pour simuler une photo prise au téléphone. Pas de flip, car un billet en miroir n'existe pas.

**Entraînement en deux phases.**
1. Base gelée : seule la tête apprend (lr 1e-3).
2. Fine-tuning des 60 dernières couches (lr 1e-5), avec les BatchNorm gelées pour éviter le bruit des petits batchs.

**Régularisation.** Dropout 0,3, label smoothing 0,1, early stopping.

## Limites

- Le dataset est trop petit, surtout pour le 10000.
- Le découpage validation/test se fait par `take`/`skip` : des dossiers séparés seraient plus sûrs.
- **Un classifieur n'est pas adapté à un usage réel** (voir ci-dessous).

## Vers la détection

Ce projet valide l'idée, mais une application réelle devrait passer à un modèle de **détection** (YOLO, SSD…) :

- **Absence de billet.** Un classifieur choisit toujours une des classes. Le seuil de confiance limite le problème sans le régler : une photo sans billet peut quand même obtenir une forte probabilité. Un détecteur, lui, peut simplement ne rien renvoyer.
- **Localisation.** Le détecteur donne la position du billet. On peut recadrer l'image et réutiliser ce recadrage pour d'autres traitements : vérification d'authenticité, lecture du numéro de série, contrôle de l'état du billet.
- **Plusieurs billets.** Un détecteur peut compter et additionner plusieurs billets sur la même photo.

La suite logique : annoter les images avec des boîtes englobantes, entraîner un détecteur léger, puis éventuellement garder ce classifieur en second étage sur les recadrages.
