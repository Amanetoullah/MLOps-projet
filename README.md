# MLOps-projet – Pipeline ML reproductible

Module **Data Engineering & MLOps** – Master IA (MLDS), Université de Nouakchott.

Classification binaire (tumeur maligne / bénigne) sur le dataset *Breast Cancer
Wisconsin* (569 observations, 30 variables) avec une régression logistique.
Le projet évolue à chaque TP :

| TP | Contenu |
|----|---------|
| TP1 | Structure du projet, modèle de référence, suivi des expériences avec **MLflow** |
| TP2 | Pipeline reproductible en 3 étapes orchestré par **DVC** |

## Structure
```
MLOps-projet/
├── params.yaml          # tous les paramètres (préparation, entraînement, MLflow)
├── dvc.yaml             # définition du pipeline (étapes, dépendances, sorties)
├── dvc.lock             # état exact de la dernière exécution (généré par DVC)
├── requirements.txt     # dépendances figées
├── src/
│   ├── prepare.py       # étape 1 : chargement + séparation train/test
│   ├── train.py         # étape 2 : entraînement du modèle
│   └── evaluate.py      # étape 3 : métriques + suivi MLflow
├── data/raw/            # données brutes          (générées, suivies par DVC)
├── data/processed/      # train.csv / test.csv    (générés, suivis par DVC)
├── models/              # model.joblib            (généré, suivi par DVC)
└── reports/metrics.json # métriques (versionnées dans Git)
```

## Le pipeline
```
params.yaml (prepare) ──► prepare ──► data/processed/train.csv, test.csv
params.yaml (train)   ──► train   ──► models/model.joblib
                          evaluate ──► reports/metrics.json + run MLflow
```

| Étape | Commande | Dépendances | Sorties |
|-------|----------|-------------|---------|
| prepare | `python -m src.prepare` | `src/prepare.py`, `prepare.*` | `data/raw/…`, `data/processed/train.csv`, `test.csv` |
| train | `python -m src.train` | `src/train.py`, `train.csv`, `train.*` | `models/model.joblib` |
| evaluate | `python -m src.evaluate` | `src/evaluate.py`, `model.joblib`, `test.csv` | `reports/metrics.json` |

## Installation (Windows, cmd)
```cmd
git clone https://github.com/Amanetoullah/MLOps-projet.git
cd MLOps-projet
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Exécuter le pipeline
```cmd
dvc repro
```
Aucune exécution manuelle n'est nécessaire : DVC lance les étapes dans l'ordre et
**ne relance que celles dont une dépendance a changé**.

Commandes utiles :
```cmd
dvc dag            # afficher le graphe des étapes
dvc metrics show   # afficher les métriques
dvc params diff    # comparer les paramètres avec le dernier commit
dvc metrics diff   # comparer les métriques avec le dernier commit
```

## Suivi des expériences (MLflow)
Chaque exécution de l'étape `evaluate` crée un run dans l'expérience
**TP2_Pipeline_DVC**, avec les paramètres, les métriques, le modèle et le commit Git.
```cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Puis ouvrir http://127.0.0.1:5000 (mode **Model training**).

## Tests de reproductibilité réalisés

| Expérience | Action | Comportement observé |
|------------|--------|----------------------|
| 1 | `dvc repro` initial | Les 3 étapes s'exécutent ; accuracy = 0.982 (identique au TP1) |
| 2 | `dvc repro` sans modification | *« Data and pipelines are up to date »* : aucune étape relancée |
| 3 | `train.C` : 1.0 → 0.1, puis `dvc repro` | `prepare` **ignorée** ; `train` et `evaluate` relancées ; accuracy = 0.974 |
| 4 | retour à `train.C = 1.0` | Résultat **restauré depuis le cache DVC**, sans réentraîner |

**Pourquoi modifier `train.C` ne relance pas la préparation ?**
`C` est déclaré comme paramètre de l'étape `train` uniquement. L'étape `prepare`
ne dépend que de `src/prepare.py` et des paramètres `prepare.*`, qui n'ont pas
changé : DVC compare les empreintes (hash) de ses dépendances et la considère à jour.

## Résultats (configuration de référence, `C = 1.0`)

| Métrique | Valeur |
|----------|--------|
| Accuracy | 0.982 |
| Precision | 0.986 |
| Recall | 0.986 |
| F1-score | 0.986 |

## Reproductibilité
- Graine aléatoire fixée (`random_state: 42`) et séparation stratifiée.
- Paramètres centralisés dans `params.yaml`, jamais écrits en dur dans le code.
- Dépendances figées dans `requirements.txt`.
- Code et métadonnées versionnés par Git ; données et modèle suivis par DVC.
