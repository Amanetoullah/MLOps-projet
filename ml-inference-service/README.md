# ml-inference-service : API d'inférence conteneurisée (TP5) et monitoring (TP6)

Service REST qui expose le modèle **`BreastCancerClassifier@champion`** du
MLflow Model Registry (TP4), déployé avec **Docker Compose**, instrumenté avec
**Prometheus** et accompagné d'une détection de **dérive des données**.

> Modèle pédagogique : ce n'est pas un dispositif médical, il ne doit pas servir à un diagnostic.

## Architecture
```
 Client / Swagger UI / curl
          │ HTTP :8000
          ▼
 ┌──────────────────┐   models:/BreastCancerClassifier@champion   ┌──────────────────────┐
 │  api (FastAPI)   │ ──────────────────────────────────────────► │ mlflow (serveur)      │
 │  /health         │      téléchargement du modèle au démarrage   │ Model Registry :5000  │
 │  /predict        │                                              │ ../mlflow_store       │
 │  /metrics        │ ◄────────────┐                               └──────────────────────┘
 └──────────────────┘              │ lecture de /metrics toutes les 5 s
                          ┌──────────────────┐
                          │ prometheus :9090 │  + règles d'alerte (alert_rules.yml)
                          └──────────────────┘
```
Le serveur MLflow de Compose réutilise le stockage `../mlflow_store` du TP4 :
l'API interroge **le même registre** que celui où le modèle a été enregistré,
validé et promu (exigence du TP5).

## Structure
```
ml-inference-service/
├── app/
│   ├── __init__.py
│   └── main.py              # endpoints, chargement MLflow, middleware de monitoring
├── scripts/test_api.py      # TP5 : tests fonctionnels + mesure de latence
├── monitoring/
│   ├── drift_detection.py   # TP6 : simulation de dérive + test KS + PSI + impact
│   ├── send_traffic.py      # TP6 : trafic stable puis dérivé vers l'API
│   └── data/                # données de référence et de production simulées
├── results/                 # résultats des tests et rapports de dérive
├── Dockerfile
├── compose.yaml             # services mlflow, api, prometheus
├── prometheus.yml           # configuration de la collecte
├── alert_rules.yml          # règles d'alerte
├── requirements.txt         # versions figées (identiques à l'entraînement)
├── .env.example             # configuration (copier en .env, jamais versionné)
└── .dockerignore
```

## Endpoints

| Méthode | Chemin | Rôle | Codes |
|---------|--------|------|-------|
| GET | `/health` | disponibilité + version du modèle chargé | 200, 503 si modèle absent |
| POST | `/predict` | 30 valeurs → classe, libellé, probabilité, version | 200, 422 entrée invalide, 503 |
| GET | `/metrics` | métriques au format Prometheus | 200 |
| GET | `/docs` | documentation interactive Swagger | 200 |

Corps de `/predict` : `{"features": [30 nombres]}`. La validation (Pydantic)
impose exactement 30 nombres. Réponse :
`{"prediction": 0, "label": "malignant", "probability": 0.99, "model_version": "1"}`
(classe 0 = maligne, 1 = bénigne, convention de scikit-learn).

## Lancer le service (cmd)
Prérequis : Docker Desktop démarré, et le modèle promu `champion` au TP4.
Le serveur MLflow local du TP4 doit être **arrêté** (Ctrl+C), car Compose utilise le port 5000.
```cmd
cd ml-inference-service
copy .env.example .env
docker compose up --build -d
docker compose ps
docker compose logs -f api
```
- API : http://localhost:8000/docs
- MLflow : http://localhost:5000
- Prometheus : http://localhost:9090 (onglets *Graph*, *Alerts*, *Status → Targets*)

Arrêt : `docker compose down` (le registre reste dans `../mlflow_store`).

## TP5 : tests et mesures
```cmd
python scripts\test_api.py
```

| Test | Objectif | Attendu | Obtenu |
|------|----------|---------|--------|
| Health check | Disponibilité | 200 | 200 |
| Requête valide | Prédiction | 200 | 200 (maligne, p = 1.00) |
| Liste trop courte (29) | Validation | 422 | 422 |
| Liste trop longue (31) | Validation | 422 | 422 |
| Type incorrect | Validation | 422 | 422 |
| Champ manquant | Validation | 422 | 422 |
| Modèle indisponible | Gestion d'erreur | 503 | 503 (test automatisé `tests/test_api.py`) |

Les résultats détaillés et la latence (moyenne, médiane, P95, P99 sur 100 requêtes)
sont enregistrés dans `results/api_tests.json`.

**Notebook ou API conteneurisée : quelles différences ?**
Dans un notebook, le modèle vit dans la mémoire d'une session interactive : il
dépend de l'environnement de la machine, de l'ordre d'exécution des cellules, et
il n'est accessible qu'à son utilisateur. L'API conteneurisée l'expose à
n'importe quel client à travers un **contrat d'interface** (HTTP, schéma JSON
validé, codes d'erreur). Elle s'exécute dans un **environnement reproductible**
(image Docker, versions figées), avec une **configuration externalisée**
(variables d'environnement) et le modèle de production désigné par le registre
(alias). Enfin, elle est **mesurable** : disponibilité, latence, logs et métriques.

## TP6 : monitoring et dérive

### 1. Logs structurés
Chaque requête produit une ligne JSON (méthode, chemin, statut, latence) :
```json
{"time": "...", "level": "INFO", "logger": "inference-api", "message": "request",
 "method": "POST", "path": "/predict", "status": 200, "latency_ms": 12.4}
```
Consultation : `docker compose logs api`.

### 2. Indicateurs exposés sur `/metrics`

| Métrique | Type | Ce qu'elle mesure | Seuil d'alerte | Action |
|----------|------|-------------------|----------------|--------|
| `up` | (Prometheus) | l'API répond à la collecte | = 0 pendant 30 s | vérifier les conteneurs, redémarrer |
| `model_loaded` | Gauge | modèle champion chargé | = 0 pendant 30 s | vérifier MLflow et l'alias |
| `api_request_duration_seconds` | Histogram | latence par endpoint (P95, P99) | P95 > 500 ms | analyser la charge, les logs |
| `api_requests_total` | Counter | requêtes par méthode, endpoint, statut | erreurs > 5 % | examiner les entrées (422) / erreurs (5xx) |
| `model_predictions_total` | Counter | répartition des classes prédites | écart marqué avec la référence (37 % maligne) | test de dérive |
| `model_prediction_confidence` | Histogram | confiance des prédictions | > 20 % des prédictions sous 0.9 | test de dérive |

Les règles sont dans `alert_rules.yml` et visibles dans Prometheus (onglet **Alerts**).
Exemples de requêtes PromQL :
```
sum by (status) (rate(api_requests_total{endpoint="/predict"}[1m]))
histogram_quantile(0.95, sum by (le) (rate(api_request_duration_seconds_bucket[1m])))
model_predictions_total
```

### 3. Dérive des données
```cmd
cd ..
python ml-inference-service\monitoring\drift_detection.py
python ml-inference-service\monitoring\send_traffic.py
```
- **Référence** : les données d'entraînement (`monitoring/data/reference.csv`).
- **Lot « stable »** : le jeu de test inchangé.
- **Lot « dérive »** : on simule un changement d'appareil d'imagerie. Les mesures
  de taille (radius, perimeter, area) sont surestimées de 25 %, et la texture est bruitée.

Pour chaque variable, on calcule le test de Kolmogorov-Smirnov (`ks_2samp`, dérive si
p < 0,05) et le PSI. Résultats (`results/drift_summary.json`) :

| Lot | Variables en dérive (KS) | Alerte (> 30 % des variables) | Accuracy | F1 | Part prédite maligne |
|-----|--------------------------|-------------------------------|----------|----|----------------------|
| stable | 0 / 30 | non | 0.982 | 0.986 | 36.8 % |
| dérive | 11 / 30 | **oui** | 0.825 | 0.839 | 54.4 % |

Exemple : `mean radius` a une moyenne de 14.07 en référence et de 17.96 en production,
avec KS = 0.45, p ≈ 0 et PSI = 1.06.

Ce que l'on observe :
- La dérive est détectée.
- Sur le lot stable, aucune fausse alerte n'est déclenchée.
- La dérive a un **impact réel** : le F1 passe de 0.986 à 0.839, sous le seuil de 0.90.
- Le modèle surestime la classe maligne, parce que des tumeurs « plus grandes » ressemblent à des tumeurs malignes.

Sans labels, on peut déjà voir cette dérive en production : la répartition des
prédictions (`model_predictions_total`) change, et la confiance baisse.

### 4. Procédure d'alerte
```
Collecte ──► Comparaison ──► Alerte ──► Investigation ──► Correction ──► Vérification
(/metrics,   (seuils, KS,     (Prometheus  (logs, qualité     (correction des   (nouvelles
 logs)        PSI)             Alerts)      des données)       données ou        métriques)
                                                               réentraînement)
```
1. **Détection** : une règle Prometheus passe à l'état *firing*, ou le test KS signale plus de 30 % de variables en dérive.
2. **Qualification** : on distingue un incident technique (latence, erreurs, modèle non chargé) d'un problème de données (dérive).
3. **Investigation** : on lit les logs JSON, puis on vérifie la qualité des nouvelles données (unités, capteur, valeurs manquantes, bug de pipeline amont).
4. **Correction** : on corrige la source des données, ou bien on réentraîne. Le nouveau modèle passe par le cycle du TP4 (validation puis promotion). En cas de régression, on revient en arrière en remettant l'alias `champion` sur la version précédente.
5. **Vérification** : on contrôle que les métriques et le test de dérive reviennent à la normale.

**Que vérifier avant de réentraîner après un data drift ?**
1. **La dérive est-elle réelle ?** Elle peut venir d'un problème de qualité ou d'un bug, par exemple un changement d'unité, un capteur défectueux ou une erreur de pipeline. Si c'est le cas, on corrige la donnée, pas le modèle.
2. **Est-elle significative en pratique, et pas seulement statistiquement ?** On regarde l'ampleur (PSI, écart de moyennes) et le nombre de variables touchées.
3. **A-t-elle un impact sur les performances ?** On évalue le modèle actuel sur des données récentes **labellisées**. Une dérive sans baisse de performance ne justifie pas un réentraînement.
4. **Dispose-t-on de données récentes représentatives et labellisées ?** Elles sont nécessaires pour entraîner une nouvelle version.
5. **La nouvelle version est-elle meilleure ?** Elle doit être comparée au champion actuel sur les mêmes données, puis validée et promue selon les règles du TP4, avec possibilité de retour arrière.
