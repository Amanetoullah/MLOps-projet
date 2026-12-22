# MLOps-projet – Pipeline ML reproductible

Module **Data Engineering & MLOps** – Master IA (MLDS), Université de Nouakchott.

Classification binaire (tumeur maligne / bénigne) sur le dataset *Breast Cancer
Wisconsin* (569 observations, 30 variables) avec une régression logistique.
Le projet évolue à chaque TP :

| TP | Contenu |
|----|---------|
| TP1 | Structure du projet, modèle de référence, suivi des expériences avec **MLflow** |
| TP2 | Pipeline reproductible en 3 étapes orchestré par **DVC** |
| TP3 | Tests automatisés (**pytest**) et intégration continue (**GitHub Actions**) |
| TP4 | **MLflow Model Registry** : enregistrement, versions, validation, alias `candidate` / `champion` |
| TP5 | API d'inférence **FastAPI** conteneurisée avec **Docker Compose** (dossier `ml-inference-service/`) |
| TP6 | Monitoring : logs structurés, **Prometheus**, détection de dérive (test de Kolmogorov-Smirnov) |
| TP7 | Chaîne complète automatisée (`run_pipeline.py`), checklist de validation, sécurité et traçabilité |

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
├── reports/metrics.json # métriques (versionnées dans Git)
├── pytest.ini           # configuration de pytest
├── tests/               # tests automatisés (TP3)
├── registry/            # TP4 : train_register.py, validate_model.py, promote_model.py
├── ml-inference-service/# TP5-TP6 : API FastAPI, Dockerfile, compose.yaml, monitoring
├── mlflow_store/        # base + artefacts du serveur MLflow partagé (non versionné)
└── .github/workflows/ml-tests.yml  # CI GitHub Actions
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

## Tests automatisés et CI (TP3)
```cmd
dvc repro
pytest
```
Les tests de données, de modèle et de performance lisent les sorties du pipeline :
il faut donc lancer `dvc repro` avant `pytest`.

| Fichier | Niveau | Ce qui est vérifié |
|---------|--------|--------------------|
| `tests/test_prepare.py` | Unitaire | split (tailles, stratification, pas de recouvrement, reproductible), `build_model`, `compute_metrics` |
| `tests/test_data.py` | Données | 569 × 31, cible binaire, aucune valeur manquante, pas de doublon, pas de fuite train/test |
| `tests/test_model.py` | Modèle + intégration | prédictions 0/1, probabilités valides, 30 variables, déterminisme, chaîne préparer → entraîner → prédire |
| `tests/test_performance.py` | Performance | **accuracy ≥ 0.90**, **F1 ≥ 0.90**, meilleur que la classe majoritaire, `metrics.json` cohérent |

Résultat local : **25 tests réussis**.

**Intégration continue** : à chaque `push` ou `pull request` vers `main`,
le workflow `.github/workflows/ml-tests.yml` s'exécute sur Ubuntu (Python 3.11) :
installation de `requirements.txt` → `dvc repro` → `pytest -v`.
Si un test échoue, le workflow devient rouge et la Pull Request ne doit pas être fusionnée.

## Model Registry MLflow (TP4)

**Objectif** : gérer le cycle de vie du modèle sous un **nom stable**
(`BreastCancerClassifier`) : chaque entraînement crée une **version**, une porte
de qualité décide si elle est acceptable, et des **alias** indiquent quelle
version est candidate et quelle version est en production.

```
train_register.py ──► version N ──► validate_model.py ──► alias "candidate"
                                    (accuracy ≥ 0.90        │
                                     et F1 ≥ 0.90)          ▼
                                                  promote_model.py ──► alias "champion"
                                                  (F1 ≥ champion actuel)    │
                                                                            ▼
                                              API : models:/BreastCancerClassifier@champion
```

| Script | Rôle |
|--------|------|
| `registry/common.py` | configuration (variables d'environnement), seuils, fonction de validation |
| `registry/train_register.py` | entraîne, journalise paramètres / métriques / modèle (signature + dépendances figées) dans l'expérience `Model_Registry_Lab`, puis **enregistre une nouvelle version** |
| `registry/validate_model.py` | recharge la version **depuis le registre**, la réévalue sur le jeu de test, écrit les tags `val_accuracy`, `val_f1_score`, `validation_status` ; si les seuils sont atteints → alias `candidate` |
| `registry/promote_model.py` | promeut le candidat validé en `champion` seulement s'il est au moins aussi bon que le champion actuel ; garde l'ancien champion dans le tag `previous_champion` (retour arrière) ; recharge le modèle par son alias |

### Lancer (cmd, depuis `ml-project`, venv activé)
```cmd
:: 1) Terminal 1 : serveur MLflow (registre + artefacts)
mlflow server --host 127.0.0.1 --port 5000 --backend-store-uri sqlite:///mlflow_store/mlflow.db --artifacts-destination ./mlflow_store/artifacts

:: 2) Terminal 2 : cycle de vie
python -m registry.train_register
python -m registry.validate_model
python -m registry.promote_model
```
Interface : http://127.0.0.1:5000 → onglet **Models** → `BreastCancerClassifier`.

### Expériences réalisées

| Version | Hyperparamètre | Accuracy | F1 | Validation | Décision |
|---------|----------------|----------|----|------------|----------|
| 1 | `C = 1.0` | 0.982 | 0.986 | validée | **promue `champion`** |
| 2 | `C = 0.1` | 0.974 | 0.979 | validée (`candidate`) | promotion **refusée** : F1 inférieur au champion |
| 3 | `C = 1e-8` | 0.632 | 0.774 | **rejetée** | jamais candidate |
| 4 | `C = 1.0` (via `run_pipeline.py`, TP7) | 0.982 | 0.986 | validée | promue `champion` (F1 égal, code plus récent) ; v1 notée `previous_champion` |

La version 3 montre la porte de qualité : un modèle sous-ajusté (il prédit
presque toujours la classe majoritaire) est enregistré pour la traçabilité,
mais il ne peut pas atteindre la production.

### Questions
**Pourquoi charger un modèle par alias plutôt que par numéro de version ?**
L'alias est une référence logique indirecte : le code consommateur (l'API)
référence `models:/BreastCancerClassifier@champion` et n'a pas à changer quand une
nouvelle version est promue. Déployer ou revenir en arrière revient à déplacer
l'alias dans le registre, sans modifier ni reconstruire le code. Le numéro de
version reste enregistré (tags, réponse de l'API) pour la traçabilité.

**Comment garantir qu'une version est prête pour la production ?**
Elle doit passer une validation automatique et reproductible : réévaluation de
l'artefact réellement stocké sur un jeu de test non vu, seuils minimaux
(accuracy et F1 ≥ 0.90), comparaison au champion actuel, et traçabilité complète
(run, paramètres, commit Git, signature, dépendances figées). Les tests (TP3)
et la surveillance après déploiement (TP6) complètent cette garantie.

## API, Docker et monitoring (TP5 et TP6)
Voir **[ml-inference-service/README.md](ml-inference-service/README.md)** :
- API FastAPI (`/health`, `/predict`, `/metrics`) ;
- Docker Compose (services mlflow, api et prometheus) ;
- tests et latence ;
- logs JSON, métriques Prometheus et règles d'alerte ;
- détection de dérive (KS, PSI) et procédure d'alerte.

## Chaîne complète automatisée (TP7)

Le script `run_pipeline.py` enchaîne toutes les briques des TP précédents et s'arrête
à la première erreur :

| # | Étape | Outil | TP |
|---|-------|-------|----|
| 1 | Données versionnées, préparation, entraînement, évaluation | `dvc repro` | TP2 |
| – | Porte de qualité : **F1 < 0.90 → refus** (`ValueError`) | `run_pipeline.py` | TP7 |
| 2 | Tests automatiques (données, modèle, performance, registre, API) | `pytest` | TP3 |
| 3 | Démarrage du serveur MLflow | Docker Compose | TP5 |
| 4 | Enregistrement d'une nouvelle version | `registry.train_register` | TP4 |
| 5 | Validation → alias `candidate` | `registry.validate_model` | TP4 |
| 6 | Promotion → alias `champion` si au moins aussi bon | `registry.promote_model` | TP4 |
| 7 | Déploiement : API et Prometheus (construction et redémarrage) | Docker Compose | TP5/TP6 |
| 8 | Tests de fumée (disponibilité, validation, latence) | `scripts/test_api.py` | TP5 |
| 9 | Vérification des métriques exposées | `/metrics` | TP6 |

```cmd
:: depuis ml-project, venv activé, Docker Desktop démarré, serveur MLflow local arrêté
python run_pipeline.py
python run_pipeline.py --C 0.5       :: nouvelle version avec un autre hyperparamètre
python run_pipeline.py --no-deploy   :: sans la partie Docker
```

### Checklist de validation

| Pipeline | Preuve | Déploiement | Preuve |
|----------|--------|-------------|--------|
| ✅ Données versionnées | `dvc.yaml`, `dvc.lock` (hash des données) | ✅ API fonctionnelle | `scripts/test_api.py` : 6/6 |
| ✅ Prétraitement reproductible | graine fixe, split stratifié, `params.yaml` | ✅ Image Docker | `Dockerfile` (python:3.11-slim, utilisateur non root) |
| ✅ Entraînement automatisé | étapes DVC `train`, `registry.train_register` | ✅ Configuration externalisée | variables d'environnement, `.env.example` |
| ✅ Métriques calculées | `reports/metrics.json`, runs MLflow | ✅ Secrets protégés | `.env` ignoré par Git et Docker, aucun secret dans le code |
| ✅ Modèle versionné | Model Registry : versions, alias `candidate` et `champion` | ✅ Logs et métriques actifs | logs JSON, `/metrics`, Prometheus et alertes |
| ✅ Tests réussis | 38 tests pytest et CI GitHub Actions | ✅ Documentation | ce README et `ml-inference-service/README.md` |

### Traçabilité

| Élément | Ce qui est tracé | Où |
|---------|------------------|----|
| Données | source (scikit-learn), hash, paramètres du split | `dvc.lock`, `params.yaml` |
| Code | commit Git, branche | Git, tag `git_commit` de chaque run MLflow |
| Expérience | paramètres, métriques, artefacts | runs MLflow (`TP2_Pipeline_DVC`, `Model_Registry_Lab`) |
| Modèle | version, signature, dépendances figées, résultats de validation | Model Registry (tags `val_*`, `validation_status`, `previous_champion`) |
| Déploiement | alias servi, version chargée, configuration | `/health` et `/predict` renvoient la version ; `compose.yaml`, `.env.example` |

### Sécurité
- **Secrets** : aucun mot de passe ni jeton dans le code. Le fichier `.env` est exclu par `.gitignore` et `.dockerignore`, et seul `.env.example` (sans secret) est versionné.
- **Conteneur** : image minimale, exécution avec un utilisateur non root, versions des dépendances figées.
- **Entrées** : le schéma est validé par Pydantic (exactement 30 nombres, sinon HTTP 422), et les erreurs sont contrôlées (503 si le modèle est indisponible, 500 sans plantage du service).
- **Déploiement contrôlé** : seule une version validée et au moins aussi bonne que le champion peut être servie.
- **Limite** : l'API de démonstration n'a pas d'authentification. En production, il faudrait ajouter une clé d'API ou OAuth2, HTTPS et une limitation de débit.

### Retour arrière (rollback)
La version précédente reste dans le registre, et son numéro est noté dans le tag
`previous_champion`. Pour revenir en arrière, on déplace l'alias, puis on redémarre l'API :
```cmd
python -c "from mlflow import MlflowClient; MlflowClient('http://localhost:5000').set_registered_model_alias('BreastCancerClassifier', 'champion', '1')"
docker compose -f ml-inference-service\compose.yaml restart api
```
