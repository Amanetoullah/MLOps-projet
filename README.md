# TP1 – Projet ML structuré et suivi des expériences avec MLflow

Module **Data Engineering & MLOps** – Master IA (MLDS).

## Objectif
Structurer un projet de Machine Learning, entraîner un modèle de référence
(régression logistique sur le dataset *Breast Cancer Wisconsin*) et tracer
chaque expérience (paramètres, métriques, artefacts) avec **MLflow**.

## Structure
```
ml-project/
├── config.yaml        # paramètres centralisés (données, modèle, MLflow)
├── requirements.txt   # dépendances figées
├── src/
│   ├── data.py        # chargement et séparation train/test
│   └── train.py       # entraînement + suivi MLflow
├── data/raw/          # données brutes (générées, non versionnées)
├── models/            # modèle entraîné (généré)
└── reports/           # métriques (générées)
```

## Installation (Windows, cmd)
```cmd
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Entraîner le modèle
```cmd
python -m src.train
```
Les paramètres se modifient dans `config.yaml` (ex. `model.C`), sans toucher au code.

## Consulter les expériences
```cmd
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Puis ouvrir http://127.0.0.1:5000 → expérience **TP1_Baseline**.

## Reproductibilité
- Graine aléatoire fixée (`random_state: 42`) et séparation stratifiée.
- Dépendances figées dans `requirements.txt`.
- Chaque run enregistre ses paramètres, ses métriques, `config.yaml` et le modèle.

## Expériences réalisées
| Run | C | Accuracy | F1-score |
|-----|---|----------|----------|
| 1   | 1.0  | 0.982 | 0.986 |
| 2   | 0.01 | 0.947 | 0.959 |

**Conclusion :** une régularisation trop forte (`C=0.01`) dégrade les performances
(−3,5 points d'accuracy). La configuration de référence retenue est `C=1.0`.
