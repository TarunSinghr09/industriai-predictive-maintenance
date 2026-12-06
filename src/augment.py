"""Synthetic record generator for the AI4I-style machine data.

New rows are drawn from the *aggregate* statistics of the original training rows
(type shares, means, spreads, correlations, tool-wear marginal and the tool-wear
failure rate per wear bin). No individual original row is copied, so the
hold-out rows cannot leak into the synthetic data. Failure labels come from the
dataset's documented failure rules (HDF, PWF, OSF), a random tool-wear failure
(TWF) inside the 200-240 min window, and a small random failure rate (RNF).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

import core  # noqa: E402

TWF_BINS = [-1, 199, 209, 219, 229, 240, 1000]


def _fit_log_speed(d: pd.DataFrame) -> tuple[float, float, float]:
    """log(speed) = a + b * log(torque) + noise  ->  (a, b, residual sd)."""
    lt, ls = np.log(d.torque), np.log(d.speed)
    b = lt.cov(ls) / lt.var()
    a = ls.mean() - b * lt.mean()
    return float(a), float(b), float(np.std(ls - (a + b * lt)))


def fit_generator(real: pd.DataFrame) -> dict:
    """Estimate generator parameters from (training) rows of the original data."""
    d = core.add_features(real)
    wear_bin = pd.cut(d.tool_wear, TWF_BINS)
    return dict(
        type_share=d.type_code.value_counts(normalize=True).sort_index().to_dict(),
        air=(d.air_temp.mean(), d.air_temp.std()),
        proc_slope=d.proc_temp.cov(d.air_temp) / d.air_temp.var(),
        proc_intercept=d.proc_temp.mean() - (d.proc_temp.cov(d.air_temp) / d.air_temp.var()) * d.air_temp.mean(),
        proc_resid_sd=float(np.std(d.proc_temp - (d.proc_temp.cov(d.air_temp) / d.air_temp.var()) * d.air_temp)),
        torque=(d.torque.mean(), d.torque.std(), d.torque.min()),
        speed_fit=_fit_log_speed(d),
        speed_range=(d.speed.min(), d.speed.max()),
        wear_values=np.sort(d.tool_wear.to_numpy()),
        twf_rate=d.groupby(wear_bin, observed=True).TWF.mean().to_dict(),
        rnf_rate=float(d.RNF.mean()),
    )


N_SYNTHETIC = 20000
SYNTH_SEED = 11
EXTENDED = core.ROOT / "data" / "ai4i2020_extended.csv"


def synthetic_training_rows(real_train: pd.DataFrame) -> pd.DataFrame:
    """The deterministic synthetic rows used for training (fitted on train rows only)."""
    return generate(fit_generator(real_train), N_SYNTHETIC, SYNTH_SEED)


def build_extended_csv(path: Path = EXTENDED) -> pd.DataFrame:
    """Original 10,000 rows + synthetic rows in the original CSV format, with a `source` column."""
    from sklearn.model_selection import train_test_split

    raw = core.load_data()
    tr_idx, _ = train_test_split(raw.index, test_size=0.25, stratify=raw.failure, random_state=42)
    syn = synthetic_training_rows(raw.loc[tr_idx])

    letter = {0: "L", 1: "M", 2: "H"}
    rng = np.random.default_rng(SYNTH_SEED)
    start = int(raw.UDI.max()) + 1
    ext = pd.DataFrame({
        "UDI": np.arange(start, start + len(syn)),
        "Product ID": [f"{letter[t]}{rng.integers(10000, 99999)}" for t in syn.type_code],
        "Type": syn.type_code.map(letter),
        "Air temperature [K]": syn.air_temp, "Process temperature [K]": syn.proc_temp,
        "Rotational speed [rpm]": syn.speed, "Torque [Nm]": syn.torque, "Tool wear [min]": syn.tool_wear,
        "Machine failure": syn.failure, "TWF": syn.TWF, "HDF": syn.HDF, "PWF": syn.PWF, "OSF": syn.OSF, "RNF": syn.RNF,
        "source": "synthetic"})
    orig = pd.read_csv(core.DATA).assign(source="original")
    out = pd.concat([orig, ext], ignore_index=True)
    path.parent.mkdir(exist_ok=True)
    out.to_csv(path, index=False)
    return out


def generate(params: dict, n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    types = np.array(list(params["type_share"].keys()))
    type_code = rng.choice(types, size=n, p=list(params["type_share"].values()))
    air = rng.normal(*params["air"], n)
    proc = params["proc_intercept"] + params["proc_slope"] * air + rng.normal(0, params["proc_resid_sd"], n)
    torque = np.clip(rng.normal(params["torque"][0], params["torque"][1], n), params["torque"][2], None)
    a, b, sd = params["speed_fit"]
    speed = np.clip(np.exp(a + b * np.log(torque) + rng.normal(0, sd, n)), *params["speed_range"])
    wear = rng.choice(params["wear_values"], size=n)

    out = pd.DataFrame(dict(
        type_code=type_code, air_temp=air.round(1), proc_temp=proc.round(1),
        speed=speed.round().astype(int), torque=torque.round(1), tool_wear=wear.astype(int)))
    d = core.add_features(out)
    hdf = d.flag_hdf.to_numpy()
    pwf = d.flag_pwf.to_numpy()
    osf = d.flag_osf.to_numpy()
    bins = pd.cut(d.tool_wear, TWF_BINS)
    p_twf = bins.map(params["twf_rate"]).astype(float).fillna(0).to_numpy()
    twf = (rng.random(n) < p_twf).astype(int)
    rnf = (rng.random(n) < params["rnf_rate"]).astype(int)
    out["TWF"], out["HDF"], out["PWF"], out["OSF"], out["RNF"] = twf, hdf, pwf, osf, rnf
    out["failure"] = ((twf + hdf + pwf + osf + rnf) > 0).astype(int)
    return out


if __name__ == "__main__":
    ext = build_extended_csv()
    print(f"Wrote {EXTENDED} with {len(ext)} rows:\n{ext.source.value_counts().to_string()}")
    print("failure rate by source:\n" + ext.groupby("source")["Machine failure"].mean().round(4).to_string())
