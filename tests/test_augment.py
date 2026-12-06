import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

import augment
import core


@pytest.fixture(scope="module")
def real_train():
    raw = core.load_data()
    idx, _ = train_test_split(raw.index, test_size=0.25, stratify=raw.failure, random_state=42)
    return raw.loc[idx]


def test_generation_is_deterministic(real_train):
    a = augment.generate(augment.fit_generator(real_train), 500, seed=3)
    b = augment.generate(augment.fit_generator(real_train), 500, seed=3)
    assert a.equals(b)


def test_synthetic_labels_follow_rules(real_train):
    syn = augment.generate(augment.fit_generator(real_train), 3000, seed=5)
    d = core.add_features(syn)
    assert (syn.HDF == d.flag_hdf).all() and (syn.PWF == d.flag_pwf).all() and (syn.OSF == d.flag_osf).all()
    modes = syn[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum(axis=1) > 0
    assert (syn.failure == modes.astype(int)).all()


def test_synthetic_looks_like_real(real_train):
    syn = augment.generate(augment.fit_generator(real_train), 10000, seed=7)
    assert abs(syn.torque.mean() - real_train.torque.mean()) < 1.0
    assert abs(syn.speed.mean() - real_train.speed.mean()) < 20
    assert 0.5 < syn.failure.mean() / real_train.failure.mean() < 1.6
    assert syn.tool_wear.between(0, 253).all() and np.isfinite(syn.speed).all()


def test_holdout_has_no_synthetic_rows():
    X, y = core.holdout()
    assert len(X) == 2500 and int(y.sum()) == 85
