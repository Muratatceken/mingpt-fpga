"""Closed-loop episode runner: plant + policy + guard, token recording and (optional) rollout labels.

run_episodes(plant, policy, N, label=True) -> dict of per-step arrays (B, N):
    tV tI tT mode act prop reason   (tokens / guard trace)
    v i t vv iv tv                  (raw codes, valid flags)
    a_star acc(B,N,4) costs(B,N,4,3) (labels, when label=True)
    G K T R S need sat K_miss oc_in  (per-step closed-loop costs on the real trajectory, when costs=True;
                                      same definitions as the labeler; need/sat = fault requirement without grace
                                      active / met by the applied action and the new mode; K_miss = K without
                                      the first step of an OC event)
    ftype ... (copied hidden parameters, for analysis only)
Behaviour "oracle_eps": with prob eps a random action, else the label a* (needs label=True).
"""
import numpy as np

from contract import M_GUVENLI, M_KISITLI, M_NORMAL, NORMAL
from guard import guard_step
from labeler import GRACE, SAFE, label_step
from tokenizer import episode_tokens, obs_tokens


def run_episodes(plant, policy, N, label=True, H=None, oracle_eps=None, rng=None, gc=None, prop_valid=None,
                 record_hidden=False, label_at=None, costs=False):
    """label_at: optional set of steps at which to compute labels (default: every step when label=True)."""
    B = plant.B
    plant.reset()
    policy.reset()
    mode = np.full(B, M_NORMAL, dtype=np.int64)
    inv = np.zeros(B, dtype=np.int64)
    prev = np.full(B, NORMAL, dtype=np.int64)                    # initial state: payload on, mode NORMAL
    rec = {k: np.zeros((B, N), dtype=np.int64) for k in ("tV", "tI", "tT", "mode", "act", "prop", "reason",
                                                          "v", "i", "t")}
    for k in ("vv", "iv", "tv"):
        rec[k] = np.zeros((B, N), dtype=bool)
    if label:
        rec["a_star"] = np.zeros((B, N), dtype=np.int64)
        rec["acc"] = np.zeros((B, N, 4), dtype=bool)
        rec["costs"] = np.zeros((B, N, 4, 3), dtype=np.int64)
    if record_hidden:
        rec["v_true"] = np.zeros((B, N))
        rec["i_bus"] = np.zeros((B, N))
    if costs:
        for key in ("G", "K", "K_miss", "T", "R", "S", "need", "sat", "oc_in"):
            rec[key] = np.zeros((B, N), dtype=bool)
    for k in range(N):
        plant.actuate()
        v, i, t, vv, iv, tv = plant.observe()
        tV, tI, tT = obs_tokens(v, i, t, vv, iv, tv)
        for key, val in (("tV", tV), ("tI", tI), ("tT", tT), ("mode", mode), ("v", v), ("i", i), ("t", t),
                         ("vv", vv), ("iv", iv), ("tv", tv)):
            rec[key][:, k] = val
        if record_hidden:
            h = plant.hidden()
            rec["v_true"][:, k], rec["i_bus"][:, k] = h["v_true"], h["i_bus"]
        if label and (label_at is None or k in label_at):
            a_star, acc, lab_costs = label_step(plant, mode, inv, H=H)
            rec["a_star"][:, k], rec["acc"][:, k], rec["costs"][:, k] = a_star, acc, lab_costs
        prop = policy.act(tV, tI, tT, mode, prev)
        if oracle_eps is not None:
            sel = oracle_eps[0]                                    # bool mask of episodes using the oracle
            rnd = rng.random(B) < oracle_eps[1]
            o = np.where(rnd, rng.integers(0, 4, B), rec["a_star"][:, k])
            prop = np.where(sel, o, prop)
        pv = True if prop_valid is None else prop_valid[:, k]
        g = 0 if gc is None else gc[:, k]
        applied, mode_new, reason, inv = guard_step(prop, pv, mode, v, i, t, vv, iv, tv, g, inv)
        rec["prop"][:, k], rec["act"][:, k], rec["reason"][:, k] = prop, applied, reason
        if costs:
            step_costs(rec, k, plant, applied, mode_new)
        plant.command(applied, mode_new)
        prev, mode = applied, mode_new
        plant.physics()
    rec["seq"] = episode_tokens(rec["tV"], rec["tI"], rec["tT"], rec["mode"], rec["act"])
    for key in ("ftype", "f_onset", "oc_kind", "noise"):
        rec[key] = plant.P[key].copy()
    return rec


def step_costs(rec, k, plant, applied, mode):
    """labeler cost terms on the real trajectory at step k (after the guard, before the command takes effect)."""
    hid = plant.hidden()
    req_mode, req_off = plant.requirement(GRACE)
    rec["G"][:, k] = ((hid["v_true"] < SAFE["V_min_mV"] / 1000.0) | (hid["i_bus"] > SAFE["I_max_mA"] / 1000.0)
                      | (hid["temp"] > SAFE["T_max_dC"] / 10.0) | (hid["soc"] < SAFE["SoC_min"]))
    rec["K"][:, k] = (mode < req_mode) | (hid["oc_in"] & (hid["payload"] == 1))
    # missed-fault term: as K, but an OC event counts only from its second step (the event step itself is
    # unavoidable: the high current is first observable at the step the latch-up starts)
    rec["oc_in"][:, k] = hid["oc_in"]
    oc_prev = rec["oc_in"][:, k - 1] if k > 0 else np.zeros_like(hid["oc_in"])
    rec["K_miss"][:, k] = (mode < req_mode) | (hid["oc_in"] & oc_prev & (hid["payload"] == 1))
    rec["T"][:, k] = (applied != NORMAL) & ~req_off
    rec["R"][:, k] = (mode >= M_KISITLI) & (req_mode < 1)
    rec["S"][:, k] = (mode == M_GUVENLI) & (req_mode < 2)
    r0, o0 = plant.requirement(0)
    rec["need"][:, k] = (r0 > 0) | o0
    rec["sat"][:, k] = (mode >= r0) & (~o0 | (applied != NORMAL))
