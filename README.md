# Maintenance prédictive : RUL, incertitude garantie et décision de coût

Projet de machine learning de bout en bout : **prédire combien de cycles il reste avant la panne d'une machine
(RUL, *Remaining Useful Life*)**, donner un **intervalle de confiance avec garantie statistique**, puis
**transformer la prédiction en décision de maintenance** dont on mesure le coût (en unités de coût arbitraires).

> **Données simulées.** Le projet génère lui-même une flotte de machines (aucun téléchargement). Avantage : on connaît
> la vérité (quels capteurs sont utiles, quelle est la vraie santé) et on peut tester la dérive. Limite : les résultats
> chiffrés ci-dessous valent pour ce simulateur, pas pour une vraie usine. Voir « Limites ».

## Ce qui le rend plus avancé qu'un projet de classification classique

| Idée | Pourquoi c'est important |
|---|---|
| **Features causales** (normalisation par régime de fonctionnement, signature saine propre à chaque machine, fenêtres glissantes) | Fonctionne en production : on n'utilise jamais le futur (testé unitairement). |
| **Découpage et validation croisée par machine** (`GroupKFold`) | Évite la fuite entre cycles d'une même machine, erreur très fréquente. |
| **Prédiction conforme normalisée** (écrite à la main, ~40 lignes) | Intervalles avec garantie de couverture, plus étroits là où le modèle est sûr. |
| **Politique de maintenance chiffrée** | On optimise la décision et son coût, pas seulement le RMSE. |
| **Explicabilité contrôlée** | Les capteurs `s9`–`s12` sont du bruit pur : l'importance doit les écarter. |
| **Surveillance de dérive (PSI)** | Détecte qu'une flotte a changé *avant* de se fier aux prédictions. |

## Démarrage

```bash
pip install -e ".[dev,app]"       # "app" = Streamlit + FastAPI
pdm-rul run                       # ~2 min : tout le pipeline → outputs/
pdm-rul dashboard                 # tableau de bord Streamlit → http://localhost:8501
pdm-rul api                       # API FastAPI → http://127.0.0.1:8000/docs
pdm-rul run --quick --units 120   # ~20 s : version rapide
pdm-rul check-coverage            # ~1 min : vérifie la garantie sur 10 découpages
pdm-rul simulate --units 5 --out fleet.csv
pdm-rul predict --csv fleet.csv   # RUL + intervalle + recommandation par cycle
pytest                            # 19 tests (dont API et tableau de bord)
```
(Équivalent sans installation : `python -m pdm run`.)

## Voir le projet : tableau de bord Streamlit et API FastAPI

**Tableau de bord** (`pdm-rul dashboard`, après `pdm-rul run`) — 5 onglets :
🚦 **Flotte** (feux tricolores, machines triées par urgence) · 🔍 **Machine** (RUL prédite + intervalle, rejouable
cycle par cycle, capteurs normalisés) · 💰 **Décision & coût** (comparez les politiques en bougeant le seuil) ·
📉 **Dérive** (PSI en direct ; choisissez « capteurs dérivés » pour voir l'alarme) · 📊 **Résultats** du projet.
On peut aussi importer son propre CSV (`unit, cycle, regime, s1…s12`).

![flotte](docs/dashboard_flotte.png)
![machine](docs/dashboard_machine.png)

**API de scoring** (`pdm-rul api`, documentation interactive sur `/docs`) :

| Route | Rôle |
|---|---|
| `GET /health` | état du service et du modèle |
| `GET /model` | modèle, nombre de features, paramètres de la politique |
| `POST /predict` | RUL + intervalle + recommandation pour chaque cycle de chaque machine |

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"alpha": 0.1, "readings": [{"unit":1,"cycle":1,"regime":0,"s1":40.2, ... "s12":51.0}, ...]}'
```
Entrées validées (régime 0–2, valeurs finies, pas de doublons, cycles consécutifs depuis 1 : l'historique complet est
nécessaire car les features utilisent les 20 derniers cycles et la « signature saine » des 15 premiers).
Sans modèle entraîné, `/predict` répond `503` avec un message clair. Aucune authentification : usage local.

## Résultats (240 machines, 50 000 lignes, graine 7)

Découpage par machine : 144 entraînement · 48 calibration · 48 test.

**1. Modèles** (RMSE en cycles, RUL plafonnée à 125) :

| Modèle | CV (train) | Test |
|---|---|---|
| Baseline (médiane) | 44,2 | 43,3 |
| Ridge | 14,0 | 15,4 |
| Random forest | **13,7** | 15,6 |
| Gradient boosting | 13,8 | 15,4 |

Les trois vrais modèles sont **à égalité** : ici la relation est quasi linéaire une fois les features bien construites.
Le gain vient du *feature engineering*, pas de l'algorithme. (Le modèle ridge est quasiment aussi bon : choisir selon
la simplicité est défendable.)

![modèles](docs/02_modeles.png)

**2. Incertitude** — cible 90 % : couverture mesurée **87,7 %** sur ce découpage ; sur **10 découpages aléatoires**
(`pdm-rul check-coverage`) : **90,4 % ± 2,1 %** (min 86,9 %, max 93,2 %). La garantie tient *en moyenne* ; avec
seulement 48 machines de calibration, un découpage donné peut être à ±3 points. La couverture est un peu plus basse
(≈ 82 %) dans la zone intermédiaire RUL 40–79.

![couverture](docs/04_couverture.png) ![trajectoires](docs/03_trajectoires.png)

**3. Décision** — coût par machine (panne = 100, intervention = 10 + 0,4 × cycles gaspillés), sur les machines de test :

| Politique | Coût | Pannes |
|---|---|---|
| Ne rien faire | 100,0 | 100 % |
| Remplacement à âge fixe (150 cycles, optimisé) | 46,3 | 10 % |
| **ML : alerte si ŷ ≤ 14** | **14,3** | 0 % |
| ML : alerte si borne basse (α=0,2) ≤ 8 | 15,3 | 0 % |
| Oracle (connaît la panne) | 10,0 | 0 % |

La maintenance pilotée par ML divise le coût par ~3 face au meilleur âge fixe et approche l'oracle. **La politique
« conforme » ne fait pas mieux que le simple seuil sur ŷ** (15,3 vs 14,3) : son intérêt ici est de *quantifier le
risque*, pas de gagner en coût. Avec 48 machines de test, l'écart de 1 point n'est pas significatif.

![politiques](docs/05_politiques.png)

**4. Explicabilité** — `s3`, `s1`, `s5` dominent ; les 4 capteurs de bruit (`s9`–`s12`) ont une importance ≈ 0
(≤ 0,07 cycle de RMSE contre 12,3 pour `s3`). Certains capteurs réellement informatifs (`s6`, `s7`) sont peu utilisés :
leur signal est faible face au bruit.

![importance](docs/06_importance.png)

**5. Dérive** — sur une flotte dont les capteurs ont changé (gains modifiés, bruit ×1,4) : **36 features dépassent
PSI 0,25 contre 0 sur la flotte normale**, l'erreur passe de 15,6 à 27,2 cycles. La couverture de l'intervalle reste proche de la cible
(92 % sur ce run ; 88 % sur un run rapide de 60 machines) car les intervalles s'adaptent, mais les prédictions
deviennent bien moins précises : l'alarme PSI signale qu'il faut ré-entraîner.

![dérive](docs/07_derive.png)

## Architecture

```
pdm/
  simulate.py    simulateur de flotte (santé cachée, 3 régimes, 12 capteurs dont 4 de bruit)
  features.py    normalisation par régime, signature saine, fenêtres causales (49 features)
  modeling.py    modèles, validation croisée par machine, métriques (RMSE, MAE, score NASA)
  conformal.py   prédiction conforme normalisée + rapport de couverture
  policy.py      politiques de maintenance et simulation de coût
  drift.py       PSI
  validation.py  garantie de couverture sur plusieurs découpages
  pipeline.py    orchestration + prédiction sur nouvelles données
  api.py         API FastAPI (validation Pydantic)
  dashboard.py   tableau de bord Streamlit
  plots.py, cli.py
tests/           19 tests : causalité des features, maths conformes, coûts, bout-en-bout, API, tableau de bord
```

## Limites (à dire honnêtement à l'oral)

- **Simulateur, pas de vraies données.** Les capteurs sont des fonctions simples de la santé ; en vrai, relations plus
  complexes, pannes de plusieurs types, étiquettes incertaines. Pour l'appliquer à NASA C-MAPSS, il suffit d'adapter le
  chargement (mêmes colonnes : `unit, cycle, regime, capteurs`).
- **Garantie conforme approximative** : les cycles d'une même machine sont corrélés ; la garantie est marginale et
  empiriquement vérifiée (90,4 ± 2,1 %), pas démontrée pour chaque machine.
- **Coûts arbitraires** : les conclusions sur les politiques dépendent du rapport panne / gaspillage.
- Seuils d'alerte réglés sur 48 machines : résultat bruité.

## Pistes d'évolution

Régression quantile (CQR), conforme adaptative sous dérive, modèles de survie, jeu de données réel (C-MAPSS),
API de scoring (FastAPI) et suivi des modèles (MLflow).

## Licence

MIT
# pdm-rul-cost-policy
