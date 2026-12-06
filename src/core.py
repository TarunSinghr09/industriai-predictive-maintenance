"""Core logic: data, model, SHAP explanation, risk scoring, recommendations."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "ai4i2020.csv"
MODEL = ROOT / "models" / "model.joblib"

RAW = {
    "Air temperature [K]": "air_temp",
    "Process temperature [K]": "proc_temp",
    "Rotational speed [rpm]": "speed",
    "Torque [Nm]": "torque",
    "Tool wear [min]": "tool_wear",
}
FEATURES = ["air_temp", "proc_temp", "speed", "torque", "tool_wear",
            "temp_diff", "power_w", "wear_torque", "type_code",
            "flag_twf", "flag_hdf", "flag_pwf", "flag_osf"]
LABELS = {
    "air_temp": "Air temperature", "proc_temp": "Process temperature",
    "speed": "Rotational speed", "torque": "Torque", "tool_wear": "Tool wear",
    "temp_diff": "Temp difference (proc - air)", "power_w": "Mechanical power",
    "wear_torque": "Wear x Torque (overstrain)", "type_code": "Product type",
    "flag_twf": "Tool-wear rule (wear >= 200 min)",
    "flag_hdf": "Heat-dissipation rule",
    "flag_pwf": "Power-band rule",
    "flag_osf": "Overstrain rule",
}
OSF_LIMIT = {0: 11000, 1: 12000, 2: 13000}  # wear x torque limit by product type L / M / H
FAILURE_MODES = {
    "TWF": "Tool Wear Failure", "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure", "OSF": "Overstrain Failure", "RNF": "Random Failure",
}
TYPE_MAP = {"L": 0, "M": 1, "H": 2}


def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA).rename(columns=RAW)
    df["Type"] = df["Type"].map(TYPE_MAP)
    return df.rename(columns={"Type": "type_code", "Machine failure": "failure"})


EXTENDED = ROOT / "data" / "ai4i2020_extended.csv"


def load_full() -> pd.DataFrame:
    """All records of the dataset (original rows first, then the additional rows)."""
    if not EXTENDED.exists():
        return load_data()
    return pd.read_csv(EXTENDED).rename(columns={**RAW, "Machine failure": "failure"})


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["temp_diff"] = d["proc_temp"] - d["air_temp"]
    d["power_w"] = d["torque"] * d["speed"] * 2 * np.pi / 60
    d["wear_torque"] = d["tool_wear"] * d["torque"]
    # Domain-rule flags: the known physical failure conditions of the machine
    d["flag_twf"] = (d["tool_wear"] >= 200).astype(int)
    d["flag_hdf"] = ((d["temp_diff"] < 8.6) & (d["speed"] < 1380)).astype(int)
    d["flag_pwf"] = ((d["power_w"] < 3500) | (d["power_w"] > 9000)).astype(int)
    d["flag_osf"] = (d["wear_torque"] > d["type_code"].map(OSF_LIMIT)).astype(int)
    return d


PARAMS_FILE = ROOT / "src" / "best_params.json"
MODEL_VERSION = 2  # bump when the training recipe changes so stale saved models are retrained
DEFAULT_PARAMS = {
    "Random Forest": dict(n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample"),
    "XGBoost": dict(n_estimators=400, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9),
}


def tuned_params() -> dict:
    """Hyper-parameters found by the cross-validated search (src/best_params.json), else defaults."""
    params = {k: dict(v) for k, v in DEFAULT_PARAMS.items()}
    if PARAMS_FILE.exists():
        for name, p in json.loads(PARAMS_FILE.read_text()).items():
            params[name] = p
    return params


def train(save: bool = True, use_synthetic: bool = True) -> dict:
    """Train on original-train rows (+ synthetic rows); evaluate only on the untouched original hold-out."""
    raw = load_data()
    tr_idx, te_idx = train_test_split(raw.index, test_size=0.25, stratify=raw["failure"], random_state=42)
    real_tr, real_te = raw.loc[tr_idx], raw.loc[te_idx]
    parts = [add_features(real_tr)[FEATURES + ["failure"]]]
    n_syn = 0
    if use_synthetic:
        import augment  # local import: augment itself imports core
        syn = add_features(augment.synthetic_training_rows(real_tr))
        parts.append(syn[FEATURES + ["failure"]])
        n_syn = len(syn)
    train_df = pd.concat(parts, ignore_index=True)
    Xtr, ytr = train_df[FEATURES], train_df["failure"]
    Xte, yte = add_features(real_te)[FEATURES], real_te["failure"]
    params = tuned_params()
    candidates = {
        "Random Forest": RandomForestClassifier(**params["Random Forest"], n_jobs=-1, random_state=42),
        "XGBoost": XGBClassifier(**params["XGBoost"], eval_metric="logloss", random_state=42),
    }
    scores, fitted = {}, {}
    for name, m in candidates.items():
        m.fit(Xtr, ytr)
        p = m.predict_proba(Xte)[:, 1]
        pred = (p >= 0.5).astype(int)
        scores[name] = dict(auc=roc_auc_score(yte, p), recall=recall_score(yte, pred),
                            precision=precision_score(yte, pred, zero_division=0),
                            f1=f1_score(yte, pred))
        fitted[name] = m
    best = max(scores, key=lambda k: scores[k]["auc"])
    bundle = {"model": fitted[best], "name": best, "scores": scores, "features": FEATURES,
              "version": MODEL_VERSION, "n_original_train": len(real_tr), "n_synthetic": n_syn,
              "n_holdout": len(real_te), "params": params[best]}
    if save:
        MODEL.parent.mkdir(exist_ok=True)
        joblib.dump(bundle, MODEL)
    return bundle


def holdout():
    """The 25% hold-out split (same split used in train) for honest evaluation."""
    df = add_features(load_data())
    _, Xte, _, yte = train_test_split(df[FEATURES], df["failure"], test_size=0.25,
                                      stratify=df["failure"], random_state=42)
    return Xte, yte


def load_bundle() -> dict:
    if not MODEL.exists():
        return train()
    bundle = joblib.load(MODEL)
    if bundle.get("features") != FEATURES or bundle.get("version") != MODEL_VERSION:  # stale saved model
        return train()
    return bundle


class Predictor:
    def __init__(self):
        self.bundle = load_bundle()
        self.model = self.bundle["model"]
        self.explainer = shap.TreeExplainer(self.model)

    def prepare(self, rows: pd.DataFrame) -> pd.DataFrame:
        return add_features(rows)[FEATURES]

    def predict(self, rows: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(self.prepare(rows))[:, 1]

    def shap_values(self, rows: pd.DataFrame) -> np.ndarray:
        sv = self.explainer.shap_values(self.prepare(rows))
        if isinstance(sv, list):          # older shap: list per class
            sv = sv[1]
        sv = np.asarray(sv)
        if sv.ndim == 3:                  # newer shap: (n, features, classes)
            sv = sv[:, :, 1]
        return sv

    def explain(self, row: pd.DataFrame, top: int = 4) -> list[tuple[str, float, float]]:
        """Return [(feature label, value, shap contribution)] sorted by |impact|."""
        sv = self.shap_values(row)[0]
        X = self.prepare(row).iloc[0]
        order = np.argsort(-np.abs(sv))[:top]
        return [(LABELS[FEATURES[i]], float(X.iloc[i]), float(sv[i])) for i in order]


def risk_level(p: float) -> str:
    if p >= 0.6:
        return "CRITICAL"
    if p >= 0.3:
        return "HIGH"
    if p >= 0.1:
        return "MEDIUM"
    return "LOW"


def status_of(p: float) -> str:
    return {"CRITICAL": "Failure imminent", "HIGH": "Warning",
            "MEDIUM": "Watch", "LOW": "Healthy"}[risk_level(p)]


def rule_flags(r: pd.Series) -> list[str]:
    """Physics-based failure-mode checks (from the AI4I dataset definition)."""
    flags = []
    power = r["torque"] * r["speed"] * 2 * np.pi / 60
    if r["tool_wear"] >= 200:
        flags.append("TWF")
    if (r["proc_temp"] - r["air_temp"]) < 8.6 and r["speed"] < 1380:
        flags.append("HDF")
    if power < 3500 or power > 9000:
        flags.append("PWF")
    limit = OSF_LIMIT[int(r["type_code"])]
    if r["tool_wear"] * r["torque"] > limit:
        flags.append("OSF")
    return flags


RECOMMENDATIONS = {
    "TWF": "Replace the cutting tool at the next stop - wear is near the 200-240 min failure window.",
    "HDF": "Check coolant flow and heat-exchanger cleaning; raise rotational speed or reduce load "
           "to restore the temperature gap.",
    "PWF": "Inspect drive/motor - power is outside the safe 3.5-9 kW band. Reduce torque or speed set-point.",
    "OSF": "Reduce torque and tool load; wear x torque is above the overstrain limit for this product type.",
}


def recommend(row: pd.Series, p: float, expl: list) -> tuple[list[str], str]:
    flags = rule_flags(row)
    actions = [RECOMMENDATIONS[f] for f in flags]
    if not actions and p >= 0.1:
        top = expl[0][0]
        actions.append(f"Model flags unusual pattern, mainly driven by {top.lower()} - schedule inspection.")
    lvl = risk_level(p)
    if lvl == "CRITICAL":
        urgency = "Stop machine / maintain immediately (< 1 hour)"
    elif lvl == "HIGH":
        urgency = "Schedule maintenance within 24 hours"
    elif lvl == "MEDIUM":
        urgency = "Plan inspection in next maintenance window"
    else:
        urgency = "No action - continue monitoring"
        actions = actions or ["All parameters within normal range."]
    return actions, urgency


def expected_loss(prob, cost_per_hour: float, downtime_hours: float):
    """Expected downtime loss = failure probability x downtime hours x cost per hour."""
    return prob * cost_per_hour * downtime_hours


def reason_text(expl: list) -> str:
    parts = []
    for name, val, s in expl[:3]:
        arrow = "raises" if s > 0 else "lowers"
        parts.append(f"{name} ({val:.1f}) {arrow} failure risk")
    return "; ".join(parts)


if __name__ == "__main__":
    b = train()
    print("Best model:", b["name"])
    for k, v in b["scores"].items():
        print(f"{k:14s} AUC={v['auc']:.3f} recall={v['recall']:.3f} precision={v['precision']:.3f}")
