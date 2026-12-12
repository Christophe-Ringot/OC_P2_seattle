# Prédiction de la consommation d'énergie des bâtiments de Seattle

![Python](https://img.shields.io/badge/Python-3.12+-3776AB?logo=python&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-F37626?logo=jupyter&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-2.3-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F7931E?logo=scikitlearn&logoColor=white)
![SHAP](https://img.shields.io/badge/SHAP-interprétabilité-FF0051)
![Seaborn](https://img.shields.io/badge/Seaborn-0.13-4C72B0)
![Matplotlib](https://img.shields.io/badge/Matplotlib-3.10-11557C)
![Poetry](https://img.shields.io/badge/Poetry-2.x-60A5FA?logo=poetry&logoColor=white)

Modèle de machine learning qui **estime la consommation annuelle d'énergie d'un
bâtiment non résidentiel** à partir de ses seules caractéristiques : surface,
usage, année de construction, quartier. Le projet couvre l'analyse et le
nettoyage des données, la prévention des fuites de données, la comparaison de
plusieurs modèles supervisés, l'optimisation et l'interprétation du modèle
retenu.

> Projet 3 de la formation **AI Engineer** d'OpenClassrooms.
> Le scénario est pédagogique, les données sont celles des relevés 2016 de la
> ville de Seattle.

## Sommaire

- [Contexte](#contexte)
- [Résultats](#résultats)
- [Démarche](#démarche)
- [Structure du projet](#structure-du-projet)
- [Installation](#installation)
- [Utilisation](#utilisation)
- [Limites](#limites)
- [Pistes d'amélioration](#pistes-damélioration)

## Contexte

Seattle vise la neutralité carbone en 2050 et s'intéresse de près à ses bâtiments
non destinés à l'habitation. Les relevés de consommation sont **coûteux à
obtenir** : la ville veut savoir si ceux de 2016 permettent d'estimer la
consommation des bâtiments qui n'ont pas encore été mesurés.

La mission comporte trois volets :

1. analyser les données pour comprendre le parc de bâtiments ;
2. comparer des modèles supervisés pour prédire la consommation d'énergie ;
3. identifier les facteurs qui pèsent le plus dans la prédiction.

La cible retenue est `SiteEnergyUse(kBtu)`, la consommation totale annuelle du
bâtiment.

## Résultats

Scores sur le jeu de test (20 % des bâtiments, jamais vus à l'entraînement), avec
les réglages par défaut de chaque modèle :

| Modèle                   | R² test, cible brute | R² test, cible en log | R² entraînement, log | Stabilité (CV), log |
| ------------------------ | -------------------- | --------------------- | -------------------- | ------------------- |
| Référence naïve (moyenne) | 0,00                | 0,00                  | 0,00                 |                     |
| Régression linéaire      | 0,58                 | 0,51                  | 0,66                 | 0,022               |
| SVR                      | -0,18                | 0,650                 | 0,76                 | 0,017               |
| **Random Forest**        | **0,63**             | **0,652**             | **0,95**             | **0,031**           |

Le R² mesure la part des écarts de consommation expliquée par le modèle. Le CV
(coefficient de variation) mesure la dispersion des scores en validation croisée :
plus il est faible, plus le modèle est stable.

- **Random Forest retenu** : il fait jeu égal avec le SVR sur la cible en log, mais
  il est bon dans les deux configurations et plus simple à interpréter.
- **Ordre de grandeur de l'erreur** : sur la cible en log, l'erreur absolue moyenne
  est de 0,49, soit un facteur d'environ 1,6 entre consommation estimée et réelle.
  Le modèle convient pour **repérer et prioriser** des bâtiments, pas pour
  remplacer un relevé.
- **Après optimisation** (432 combinaisons d'hyperparamètres), le R² moyen en
  validation croisée atteint **0,687**.
- **Un modèle plus simple suffit** : avec la moitié des variables encodées (61 sur
  123), le R² sur le test reste autour de 0,65.

### Ce qui détermine la consommation

![Dix variables les plus importantes](docs/images/importance_variables.png)

La **surface** domine nettement : surface totale, surface des bâtiments et surface
de l'usage principal occupent les trois premières places. Viennent ensuite le
nombre d'étages, la surface du deuxième usage et l'année de construction.

![Analyse SHAP](docs/images/shap_beeswarm.png)

L'analyse SHAP confirme ce classement et donne le sens des effets : une grande
surface (en rouge) tire la prédiction vers le haut, alors qu'un usage d'entrepôt
la tire vers le bas.

<details>
<summary>Courbes d'apprentissage et réduction du nombre de variables</summary>

![Courbes d'apprentissage](docs/images/courbes_apprentissage.png)

Le score de validation progresse encore avec le nombre de bâtiments : davantage de
données aiderait le modèle. L'écart avec le score d'entraînement révèle un
surapprentissage.

![Réduction du nombre de variables](docs/images/reduction_variables.png)

</details>

## Démarche

```mermaid
flowchart TB
    A[Relevés 2016<br/>3 376 bâtiments] --> B[Filtre non résidentiel<br/>1 668 bâtiments]
    B --> C[Relevés conformes<br/>1 548 bâtiments]
    C --> D[Retrait des valeurs extrêmes<br/>1 499 bâtiments]
    D --> E[Exclusion des variables<br/>qui révèlent la réponse]
    E --> F[Séparation 80 / 20<br/>et prétraitement]
    F --> G[Comparaison de 4 modèles<br/>cible brute et cible en log]
    G --> H[Random Forest<br/>GridSearchCV]
    H --> I[Interprétation<br/>importance, SHAP]
    H --> J[Courbes d'apprentissage<br/>réduction des variables]
```

1. **Nettoyage** : retrait des logements collectifs, des relevés non conformes ou
   remplis par défaut, des colonnes constantes et de celles vides à plus de 50 %.
   Les noms de quartiers sont harmonisés (19 écritures ramenées à 14).
2. **Valeurs extrêmes** : des seuils fixes écartent 49 bâtiments hors norme, par
   exemple au-delà de 50 millions de kBtu par an.
3. **Prévention des fuites de données** : les consommations par source d'énergie,
   les intensités énergétiques, les émissions et le score ENERGY STAR sont exclus,
   car ils ne sont connus qu'une fois la consommation mesurée.
4. **Prétraitement** : médiane pour les valeurs numériques manquantes,
   normalisation, regroupement des catégories rares (moins de 0,5 %) et encodage
   one-hot. Les seuils sont calculés sur l'entraînement seul. Il reste 16
   variables : 8 numériques et 8 catégorielles.
5. **Transformation de la cible** : quelques gros bâtiments étirent la distribution.
   Le passage au logarithme réduit leur poids et rend le SVR exploitable.
6. **Comparaison** : même séparation et mêmes métriques (R², MAE, RMSE) pour tous
   les modèles, complétées par une validation croisée à 5 plis.
7. **Optimisation** : `GridSearchCV` à 3 plis sur 5 hyperparamètres.
8. **Interprétation** : importance des variables, puis valeurs SHAP.

## Structure du projet

```
.
├── 01_nettoyage.ipynb          # exploration, nettoyage, export des données propres
├── 02_model.ipynb              # prétraitement, modèles, optimisation, interprétation
├── presentation.pdf            # présentation des résultats
├── presentation_model.md       # source Marp de la présentation
├── assets/
│   ├── 2016_Building_Energy_Benchmarking.csv         # données d'origine
│   ├── 2016_Building_Energy_Benchmarking_clean.csv   # données nettoyées
│   ├── P3_template_modelistation_supervisee_data_scientist.ipynb   # modèle fourni
│   └── img_support/            # images de la présentation
├── docs/images/                # figures de ce README, issues des notebooks
├── pyproject.toml              # dépendances
└── poetry.lock                 # versions figées
```

## Installation

### Prérequis

| Outil                                                  | Version | Utilité                   |
| ------------------------------------------------------ | ------- | ------------------------- |
| [Python](https://www.python.org/downloads/)            | ≥ 3.12  | exécuter les notebooks    |
| [Poetry](https://python-poetry.org/docs/#installation) | 2.x     | installer les dépendances |
| VS Code (extension Jupyter) ou équivalent              | récent  | ouvrir les notebooks      |

Les données sont incluses dans le dépôt et aucun GPU n'est nécessaire.

### 1. Cloner le dépôt

```bash
git clone https://github.com/Christophe-Ringot/OC_P3_Prediction_Energie_Batiments.git
cd OC_P3_Prediction_Energie_Batiments
```

### 2. Installer les dépendances

```bash
poetry install --no-root
```

## Utilisation

Ouvrir les notebooks avec l'environnement créé par Poetry comme noyau, puis
exécuter toutes les cellules dans l'ordre :

1. **`01_nettoyage.ipynb`** produit le fichier de données nettoyées. Les
   analyses univariée et bivariée y sont interactives : un menu permet de choisir
   les variables à afficher.
2. **`02_model.ipynb`** entraîne et compare les modèles. La recherche
   d'hyperparamètres lance près de 1 300 entraînements, c'est l'étape la plus
   longue.

Le fichier nettoyé est déjà fourni : le second notebook peut être lancé seul. Les
résultats sont conservés dans les notebooks et consultables sur GitHub sans rien
exécuter.

## Limites

- **Surapprentissage** : le R² du Random Forest passe de 0,95 à l'entraînement à
  0,65 sur le test.
- **Volume réduit** : 1 499 bâtiments et une seule année de relevés.
- **Très gros bâtiments hors périmètre** : ils sont écartés au nettoyage, le modèle
  ne doit donc pas servir à les estimer.
- **Émissions de CO2 non modélisées** : seule la consommation d'énergie est prédite.
- **Modèle optimisé évalué en validation croisée** : son score sur le jeu de test
  n'est pas mesuré séparément.

## Pistes d'amélioration

- Créer de nouvelles variables : surface par étage, interaction entre usage et
  surface, présence de gaz ou de vapeur.
- Tester des modèles de gradient boosting (XGBoost, LightGBM).
- Réduire le surapprentissage en contraignant davantage les arbres.
- Ajouter les relevés d'autres années.
- Étendre la démarche aux émissions de CO2.

## Auteur

**Christophe Ringot** : [GitHub](https://github.com/Christophe-Ringot) ·
[Hugging Face](https://huggingface.co/christophe-ringot)
