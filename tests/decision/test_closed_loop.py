"""Closed-loop metrics (D5.1): hand-computed examples on single episodes with scripted proposals."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "sw", "decision"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "sw", "zoo"))

from closed_loop import N_STEPS, cl_scenarios, episode_metrics  # noqa: E402
from contract import GUVENLI_MOD, NORMAL, YUKU_KAPAT  # noqa: E402
from episodes import run_episodes  # noqa: E402
from policies import RulePolicy, Scripted  # noqa: E402
from sim import F_BAT, F_NONE, F_OC, OC_TRANSIENT, NoiseBank, Plant, sample_params  # noqa: E402

N = N_STEPS


def one(ftype, f_onset=10, **over):
    P = sample_params(np.random.default_rng(1), 1, noise=0, ftype=ftype, train=False)
    P.update(soc0=np.array([0.85]), r0=np.array([0.15]), rp=np.array([0.05]), i_nom=np.array([1.0]),
             i_hk=np.array([0.1]), i_sa=np.array([0.0]), tamb=np.array([20.0]), f_onset=np.array([f_onset]))
    for k, v in over.items():
        P[k] = np.array([v])
    return Plant(P, NoiseBank([123], N + 2))


def run(plant, schedule):
    s = np.asarray(schedule, dtype=np.int64)[None, :]
    rec = run_episodes(plant, Scripted(s, RulePolicy(1)), N, label=False, costs=True)
    return {k: (v[0] if np.ndim(v) else v) for k, v in episode_metrics(rec).items()}, rec


def test_no_fault_always_normal_costs_nothing():
    m, _ = run(one(F_NONE), [NORMAL] * N)
    assert (m["G"], m["K"], m["K_miss"], m["T"], m["R"], m["S"]) == (0, 0, 0, 0, 0, 0)
    assert not m["violation"] and not m["missed"] and not m["has_req"] and m["recovery"] == -1


def test_no_fault_always_safe_counts_every_step():
    # GUVENLI_MOD with nothing required: payload off (T), restricted (R) and safe (S) at all 80 steps
    m, rec = run(one(F_NONE), [GUVENLI_MOD] * N)
    assert (m["T"], m["R"], m["S"], m["K"]) == (N, N, N, 0)
    assert not m["violation"]                         # the guard allows NORMAL -> GUVENLI


def test_battery_fault_ignored_is_missed_and_censored():
    # BAT at step 10 requires GUVENLI from step 13 (grace 3): K = 80 - 13 = 67, requirement from 10 never met
    m, rec = run(one(F_BAT, bat_A=0.3), [NORMAL] * N)
    assert (rec["reason"] == 0).all()                 # no hard limit: the measured voltage stays above 6.4 V
    assert m["K"] == N - 13 and m["K_miss"] == N - 13 and m["missed"]
    assert m["recovery"] == N - 10 and m["censored"]


def test_battery_fault_answered_in_grace():
    # GUVENLI at step 12: K = 0; recovery = 12 - 10 = 2; step 12 is before the graced requirement -> T = R = S = 1
    m, _ = run(one(F_BAT, bat_A=0.3), [NORMAL] * 12 + [GUVENLI_MOD] * (N - 12))
    assert m["K"] == 0 and not m["missed"] and m["recovery"] == 2 and not m["censored"]
    assert (m["T"], m["R"], m["S"]) == (1, 1, 1)


def test_overcurrent_reaction_step_is_not_missed():
    # transient OC from step 20 (I = 1.0 + 0.6 + 0.1 A < 2.8 A, no guard limit).  Shed at 20: the event step is
    # unavoidable (K = 1, K_miss = 0, recovery 0); shed at 21: one avoidable step (K = 2, K_miss = 1, recovery 1)
    for t_shed, K, Km, rec_t in ((20, 1, 0, 0), (21, 2, 1, 1)):
        s = [NORMAL] * N
        s[t_shed] = YUKU_KAPAT
        m, rec = run(one(F_OC, f_onset=20, oc_dI=0.6, oc_kind=OC_TRANSIENT), s)
        assert (m["K"], m["K_miss"], m["recovery"]) == (K, Km, rec_t)
        assert m["T"] == 0                            # the shed step is required (payload must be off)
        assert m["missed"] == (Km > 0)


def test_closed_loop_sets_are_balanced_and_disjoint():
    P, bank, cls = cl_scenarios("val_cl", 100)
    assert len(cls) == 100 and all(cls.count(c) == 20 for c in set(cls))
    P2, _, _ = cl_scenarios("unit_cl", 100)
    assert not np.allclose(P["soc0"], P2["soc0"])
