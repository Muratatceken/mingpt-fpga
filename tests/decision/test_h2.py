"""H2 estimator (final_eval.logit_cluster): pair-clustered logistic regression, checked against statsmodels.

The reference in data/h2_ref.json was produced by statsmodels (see its "source" field) on the synthetic rows in
data/h2_ref.npz; the analysis environment cannot import statsmodels (numpy 2 vs. pandas 1.4 ABI), so the numpy
estimator in final_eval.py is what runs and this test pins it to statsmodels' numbers.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "sw", "decision"))

import final_eval as FE  # noqa: E402


def test_h2_matches_statsmodels():
    R = np.load(os.path.join(HERE, "data", "h2_ref.npz"))["rows"].astype(np.int64)
    ref = json.load(open(os.path.join(HERE, "data", "h2_ref.json")))
    assert ref["names"] == FE.H2_COLS
    X, y, g = FE.h2_design(R)
    fit = FE.logit_cluster(X, y, g)
    for k in ("params", "bse", "p", "ci"):
        np.testing.assert_allclose(np.asarray(fit[k]), np.asarray(ref[k]), rtol=1e-7, atol=1e-12, err_msg=k)
    assert fit["n_groups"] == len(np.unique(R[:, 0]))


def test_h2_separation_is_reported():
    # GRU always right, LM always wrong at every d: the interaction is not identifiable -> error, not a number
    R = np.array([(j, lm, d, s, 1 - lm) for j, d in enumerate([2, 8, 16] * 20) for lm in (0, 1) for s in range(3)])
    X, y, g = FE.h2_design(R)
    try:
        FE.logit_cluster(X, y, g)
    except RuntimeError:
        return
    raise AssertionError("separation not detected")
