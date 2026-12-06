# INDUSTRIAI - Industrial Predictive Maintenance Platform

![CI](https://github.com/TarunSinghr09/industriai-predictive-maintenance/actions/workflows/ci.yml/badge.svg)

Predicts machine failure, explains every prediction with SHAP, prioritizes risk and recommends maintenance actions.

**Live demo:** https://industriai.streamlit.app

## Screenshots
**Fleet overview** - plant health, top-risk machines and per-machine drill-down

![Fleet overview](docs/fleet-overview.png)

**Live monitoring** - simulated real-time sensor stream with live charts and a risk-prioritized queue

![Live monitoring](docs/live-monitoring.png)

**Machine check** - manual input with status, risk, SHAP reason and maintenance advice

![Machine check](docs/machine-check.png)

**Maintenance planner** - expected loss, work orders and net benefit of servicing

![Maintenance planner](docs/maintenance-planner.png)

**Model performance** - confusion matrix, ROC and PR curves, threshold control, SHAP

![Model performance](docs/model-performance.png)

**Data explorer**

![Data explorer](docs/data-explorer.png)

## Pages
| Page | What it does |
|---|---|
| Fleet Overview | Plant health, top-risk machines, per-machine drill-down |
| Live Monitoring | Dataset replayed row by row as a simulated sensor stream |
| Machine Check | Manual input form with preset failure scenarios |
| Maintenance Planner | Expected downtime loss, work orders, net benefit of servicing |
| Model Performance | Confusion matrix, ROC, PR curve, threshold tuning, SHAP |
| Data Explorer | Failure modes, distributions, correlations, raw data |
| About | Pipeline, limitations, stack |

## Features
- **Live monitoring:** the AI4I 2020 dataset is replayed row by row as simulated sensor readings, with live Plotly charts and a risk-prioritized maintenance queue.
- **Manual check:** enter air/process temperature, speed, torque and tool wear to get status, risk %, SHAP reason and recommended actions instantly.
- **Explainability:** SHAP (TreeExplainer) per-prediction and global feature importance.
- **Maintenance logic:** physics-based failure-mode rules (tool wear, heat dissipation, power, overstrain) combined with model risk.

## Model
Random Forest and XGBoost are trained on engineered features (temperature difference, mechanical power, wear x torque) plus four domain-rule flags (tool wear, heat dissipation, power band, overstrain); the one with the best ROC-AUC is deployed.

| Model | ROC-AUC | Recall | Precision | F1 |
|---|---|---|---|---|
| Random Forest | 0.981 | 0.835 | 1.000 | 0.910 |
| XGBoost (deployed) | 0.987 | 0.835 | 1.000 | 0.910 |

Evaluated on a 25% stratified hold-out of the **original** data (2,500 rows, 85 failures) at the default threshold 0.5. Hyper-parameters were tuned with a cross-validated randomised search (`src/best_params.json`), never on the hold-out. 5-fold cross-validation gives F1 0.916 +/- 0.021 for both models.

**Extended dataset.** `data/ai4i2020_extended.csv` holds the 10,000 original rows plus 20,000 synthetic rows (column `source`). Synthetic rows are generated from the training data's statistics (means, spreads, correlations, tool-wear distribution) with labels from the dataset's failure rules (`src/augment.py`), and are used for **training only**; no synthetic row is ever in the test set. Regenerate with `python src/augment.py`.

**Why recall stops at about 0.84:** the model catches every heat, power and overstrain failure (71 of 71). The missed ones are Tool Wear Failures, which the dataset generates at a random point between 200 and 240 min of wear, so they cannot be predicted from the sensor values. Flagging every high-wear machine would raise recall to 0.98 but drop precision to 0.31.

The dataset is simulated/synthetic (UCI AI4I 2020) and its failure rules are known, which the rule flags exploit, so results are a prototype benchmark, not proof of real-plant performance.

## Tech stack
Python, Pandas, scikit-learn, XGBoost, SHAP, Streamlit, Plotly, pytest, GitHub Actions, Docker.

## Run locally
```
py -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\python src\core.py
.venv\Scripts\python -m streamlit run app.py
```

## Run with Docker
```
docker build -t industriai .
docker run -p 8501:8501 industriai
```
The image is built on every push by CI and was also run locally (Docker Desktop, health check and UI verified).

## Tests
```
pip install -r requirements-dev.txt
ruff check .
pytest -q
```

## Structure
```
app.py            Fleet Overview (home page)
pages/            Live Monitoring, Machine Check, Planner, Model Performance, Data Explorer, About
src/core.py       data, features, models, SHAP, risk and recommendations
src/ui.py         shared Streamlit helpers (charts, fleet, caching)
tests/            unit tests
Dockerfile        container build
.github/workflows CI
```

## Future work
Real sensor ingestion (MQTT/OPC-UA), model drift monitoring, per-failure-mode classifiers, alert notifications.
