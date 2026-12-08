"""Tracking metrics shared by the AV and Robot branches (given code, not a TODO).

The three metric families follow the reference implementation TrackEval
(https://github.com/JonathonLuiten/TrackEval, files ``trackeval/metrics/clear.py``,
``identity.py`` and ``hota.py``) step by step, so the numbers match TrackEval on the
same input. ``_research/metrics-vs-trackeval.md`` records that check.

Input: one ``Sequence`` = per frame the ground-truth ids, the tracker ids and a
similarity matrix ``sim[g, t]`` in [0, 1]:

* Robot (image boxes): ``sim = IoU`` of the two boxes.
* AV (BEV centres): ``sim = max(0, 1 - d / 4 m)``, so ``sim >= 0.5`` means "centres within
  2 m", the matching distance of the nuScenes tracking benchmark.

* CLEAR-MOT (Bernardin & Stiefelhagen 2008): MOTA = 1 - (FN + FP + IDSW) / GT, with a
  match threshold ``sim >= 0.5`` and matches kept from the previous frame when possible.
* Identity (Ristani et al. 2016): one global one-to-one mapping between gt ids and tracker
  ids; IDF1 = 2 IDTP / (2 IDTP + IDFP + IDFN).
* HOTA (Luiten et al. 2021): for alpha = 0.05 ... 0.95, DetA = TP / (TP + FN + FP),
  AssA = mean over TP of the track-level Jaccard, HOTA_alpha = sqrt(DetA * AssA);
  HOTA is the mean over the 19 alphas.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .assign import linear_sum_assignment

__all__ = ["Sequence", "clear_mot", "identity", "hota", "evaluate", "iou_matrix", "dist_similarity",
           "ALPHAS", "AV_SIM_SCALE_M"]

EPS = np.finfo(float).eps
ALPHAS = np.arange(0.05, 0.99, 0.05)
AV_SIM_SCALE_M = 4.0


@dataclass
class Sequence:
    """Per-frame gt ids, tracker ids and similarity matrices of one run."""

    gt_ids: list = field(default_factory=list)
    tr_ids: list = field(default_factory=list)
    sims: list = field(default_factory=list)

    def add(self, gt_ids, tr_ids, sim):
        gt_ids = np.asarray(gt_ids, dtype=int).reshape(-1)
        tr_ids = np.asarray(tr_ids, dtype=int).reshape(-1)
        sim = np.asarray(sim, dtype=float).reshape(len(gt_ids), len(tr_ids))
        if len(set(gt_ids.tolist())) != len(gt_ids) or len(set(tr_ids.tolist())) != len(tr_ids):
            raise ValueError("an id appears twice in one frame")
        if sim.size and (np.nanmin(sim) < -1e-9 or np.nanmax(sim) > 1 + 1e-9 or not np.all(np.isfinite(sim))):
            raise ValueError("similarity must be finite and in [0, 1]")
        self.gt_ids.append(gt_ids)
        self.tr_ids.append(tr_ids)
        self.sims.append(np.clip(sim, 0.0, 1.0))

    def relabel(self):
        """Map ids to 0..n-1 (TrackEval does this in its preprocessing)."""
        g_u = sorted({int(i) for a in self.gt_ids for i in a})
        t_u = sorted({int(i) for a in self.tr_ids for i in a})
        gm = {v: k for k, v in enumerate(g_u)}
        tm = {v: k for k, v in enumerate(t_u)}
        gt = [np.array([gm[int(i)] for i in a], dtype=int) for a in self.gt_ids]
        tr = [np.array([tm[int(i)] for i in a], dtype=int) for a in self.tr_ids]
        return gt, tr, len(g_u), len(t_u)


def iou_matrix(a, b):
    """IoU between boxes ``a (n, 4)`` and ``b (m, 4)`` given as ``[x1, y1, x2, y2]``."""
    a = np.asarray(a, float).reshape(-1, 4)
    b = np.asarray(b, float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, EPS), 0.0)


def dist_similarity(a, b, scale=AV_SIM_SCALE_M):
    """``max(0, 1 - d / scale)`` between points ``a (n, 2)`` and ``b (m, 2)``."""
    a = np.asarray(a, float).reshape(-1, 2)
    b = np.asarray(b, float).reshape(-1, 2)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    d = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=2)
    return np.clip(1.0 - d / scale, 0.0, 1.0)


def clear_mot(seq: Sequence, threshold: float = 0.5) -> dict:
    """CLEAR-MOT as in TrackEval ``clear.py`` (MOTA, MOTP, IDSW, Frag, MT/PT/ML)."""
    gt, tr, n_gt, _ = seq.relabel()
    n_gt_dets = sum(len(g) for g in gt)
    n_tr_dets = sum(len(t) for t in tr)
    if n_gt_dets == 0 or n_tr_dets == 0:       # TrackEval returns early: MOTA = MOTP = 0, only counts set
        return {"MOTA": 0.0, "MOTP": 0.0, "TP": 0, "FN": n_gt_dets, "FP": n_tr_dets if n_gt_dets == 0 else 0, "IDSW": 0,
                "Frag": 0, "GT": n_gt_dets, "MT": 0, "PT": 0, "ML": n_gt if n_tr_dets == 0 else 0, "gt_tracks": n_gt}
    tp = fn = fp = idsw = 0
    motp_sum = 0.0
    gt_count = np.zeros(n_gt)
    gt_matched = np.zeros(n_gt)
    gt_frag = np.zeros(n_gt)
    prev_tr = np.full(n_gt, np.nan)
    prev_step_tr = np.full(n_gt, np.nan)
    for g, t, s in zip(gt, tr, seq.sims):
        if len(g) == 0:
            fp += len(t)
            continue
        if len(t) == 0:
            fn += len(g)
            gt_count[g] += 1  # TrackEval keeps prev_step_tr as is here
            continue
        score = 1000.0 * (t[None, :] == prev_step_tr[g][:, None]) + s
        score[s < threshold - EPS] = 0.0
        r, c = linear_sum_assignment(-score)
        ok = score[r, c] > 0 + EPS
        r, c = r[ok], c[ok]
        mg, mt = g[r], t[c]
        prev = prev_tr[mg]
        idsw += int(np.sum(~np.isnan(prev) & (mt != prev)))
        gt_count[g] += 1
        gt_matched[mg] += 1
        not_prev = np.isnan(prev_step_tr)
        prev_tr[mg] = mt
        prev_step_tr[:] = np.nan
        prev_step_tr[mg] = mt
        gt_frag += not_prev & ~np.isnan(prev_step_tr)
        tp += len(mg)
        fn += len(g) - len(mg)
        fp += len(t) - len(mg)
        if len(mg):
            motp_sum += float(np.sum(s[r, c]))
    seen = gt_count > 0
    ratio = gt_matched[seen] / gt_count[seen]
    return {"MOTA": (tp - fp - idsw) / max(1.0, tp + fn), "MOTP": motp_sum / max(1.0, tp),
            "TP": int(tp), "FN": int(fn), "FP": int(fp), "IDSW": int(idsw),
            "Frag": int(np.sum(gt_frag[gt_frag > 0] - 1)), "GT": int(tp + fn),
            "MT": int(np.sum(ratio > 0.8)), "PT": int(np.sum((ratio >= 0.2) & (ratio <= 0.8))),
            "ML": int(np.sum(ratio < 0.2)), "gt_tracks": int(seen.sum())}


def identity(seq: Sequence, threshold: float = 0.5) -> dict:
    """IDF1 / IDP / IDR as in TrackEval ``identity.py`` (one global id mapping)."""
    gt, tr, n_gt, n_tr = seq.relabel()
    if n_gt == 0 or n_tr == 0:
        n_g = sum(len(g) for g in gt)
        n_t = sum(len(t) for t in tr)
        return {"IDF1": 0.0, "IDP": 0.0, "IDR": 0.0, "IDTP": 0, "IDFN": int(n_g), "IDFP": int(n_t)}
    pot = np.zeros((n_gt, n_tr))
    gt_count = np.zeros(n_gt)
    tr_count = np.zeros(n_tr)
    for g, t, s in zip(gt, tr, seq.sims):
        ig, it = np.nonzero(s >= threshold)
        np.add.at(pot, (g[ig], t[it]), 1)
        gt_count[g] += 1
        tr_count[t] += 1
    n = n_gt + n_tr
    fp_mat = np.zeros((n, n))
    fn_mat = np.zeros((n, n))
    fp_mat[n_gt:, :n_tr] = 1e10
    fn_mat[:n_gt, n_tr:] = 1e10
    for i in range(n_gt):
        fn_mat[i, :n_tr] = gt_count[i]
        fn_mat[i, n_tr + i] = gt_count[i]
    for j in range(n_tr):
        fp_mat[:n_gt, j] = tr_count[j]
        fp_mat[j + n_gt, j] = tr_count[j]
    fn_mat[:n_gt, :n_tr] -= pot
    fp_mat[:n_gt, :n_tr] -= pot
    r, c = linear_sum_assignment(fn_mat + fp_mat)
    idfn = int(round(fn_mat[r, c].sum()))
    idfp = int(round(fp_mat[r, c].sum()))
    idtp = int(round(gt_count.sum() - idfn))
    return {"IDF1": idtp / max(1.0, idtp + 0.5 * idfp + 0.5 * idfn), "IDP": idtp / max(1.0, idtp + idfp),
            "IDR": idtp / max(1.0, idtp + idfn), "IDTP": idtp, "IDFN": idfn, "IDFP": idfp}


def hota(seq: Sequence) -> dict:
    """HOTA, DetA, AssA, LocA (means over alpha) as in TrackEval ``hota.py``."""
    gt, tr, n_gt, n_tr = seq.relabel()
    A = len(ALPHAS)
    n_g = sum(len(g) for g in gt)
    n_t = sum(len(t) for t in tr)
    if n_t == 0 or n_g == 0:
        return {"HOTA": 0.0, "DetA": 0.0, "AssA": 0.0, "LocA": 1.0, "HOTA_alpha": [0.0] * A,
                "DetRe": 0.0, "DetPr": 0.0, "AssRe": 0.0, "AssPr": 0.0}
    pot = np.zeros((n_gt, n_tr))
    gt_count = np.zeros((n_gt, 1))
    tr_count = np.zeros((1, n_tr))
    for g, t, s in zip(gt, tr, seq.sims):
        if len(g) == 0 or len(t) == 0:
            gt_count[g, 0] += 1
            tr_count[0, t] += 1
            continue
        denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
        sim_iou = np.zeros_like(s)
        mask = denom > 0 + EPS
        sim_iou[mask] = s[mask] / denom[mask]
        pot[g[:, None], t[None, :]] += sim_iou
        gt_count[g, 0] += 1
        tr_count[0, t] += 1
    gas = pot / (gt_count + tr_count - pot)
    matches = [np.zeros_like(pot) for _ in range(A)]
    TP = np.zeros(A)
    FN = np.zeros(A)
    FP = np.zeros(A)
    loc = np.zeros(A)
    for g, t, s in zip(gt, tr, seq.sims):
        if len(g) == 0:
            FP += len(t)
            continue
        if len(t) == 0:
            FN += len(g)
            continue
        score = gas[g[:, None], t[None, :]] * s
        r, c = linear_sum_assignment(-score)
        for a, alpha in enumerate(ALPHAS):
            ok = s[r, c] >= alpha - EPS
            ra, ca = r[ok], c[ok]
            TP[a] += len(ra)
            FN[a] += len(g) - len(ra)
            FP[a] += len(t) - len(ra)
            if len(ra):
                loc[a] += float(np.sum(s[ra, ca]))
                matches[a][g[ra], t[ca]] += 1
    ass_a = np.zeros(A)
    ass_re = np.zeros(A)
    ass_pr = np.zeros(A)
    for a in range(A):
        m = matches[a]
        ass_a[a] = np.sum(m * (m / np.maximum(1, gt_count + tr_count - m))) / max(1.0, TP[a])
        ass_re[a] = np.sum(m * (m / np.maximum(1, gt_count))) / max(1.0, TP[a])
        ass_pr[a] = np.sum(m * (m / np.maximum(1, tr_count))) / max(1.0, TP[a])
    loc = np.maximum(1e-10, loc) / np.maximum(1e-10, TP)
    det_a = TP / np.maximum(1, TP + FN + FP)
    h = np.sqrt(det_a * ass_a)
    return {"HOTA": float(h.mean()), "DetA": float(det_a.mean()), "AssA": float(ass_a.mean()),
            "LocA": float(loc.mean()), "HOTA_alpha": [float(v) for v in h],
            "DetRe": float((TP / np.maximum(1, TP + FN)).mean()), "DetPr": float((TP / np.maximum(1, TP + FP)).mean()),
            "AssRe": float(ass_re.mean()), "AssPr": float(ass_pr.mean())}


def evaluate(seq: Sequence) -> dict:
    """All three families in one flat dict (rounded for CSV)."""
    out = {}
    for fam in (clear_mot(seq), identity(seq), hota(seq)):
        for k, v in fam.items():
            if k == "HOTA_alpha":
                continue
            out[k] = round(float(v), 4) if isinstance(v, float) else v
    return out


def keep_not_ignored(sim_gt, sim_ign, threshold=0.5):
    """MOTChallenge-style preprocessing: which tracker outputs to keep in one frame.

    Trackers are matched one-to-one (Hungarian, similarity ≥ ``threshold``) against the scored ground
    truth **and** the "ignore" objects together (objects the sensor sees but that are outside the scored
    region: too near, too far, off to the side). A tracker matched to an ignore object is removed: it is
    neither a TP nor an FP. ``sim_gt`` (G, T), ``sim_ign`` (I, T). Returns a boolean mask over trackers.
    """
    sim_gt = np.asarray(sim_gt, float)
    sim_ign = np.asarray(sim_ign, float)
    T = sim_ign.shape[1] if sim_ign.ndim == 2 else (sim_gt.shape[1] if sim_gt.ndim == 2 else 0)
    keep = np.ones(T, bool)
    if T == 0 or sim_ign.size == 0:
        return keep
    allsim = np.vstack([sim_gt.reshape(-1, T), sim_ign.reshape(-1, T)])
    G = allsim.shape[0] - sim_ign.shape[0]
    ok = allsim >= threshold - np.finfo(float).eps
    r, c = linear_sum_assignment(-np.where(ok, allsim, 0.0))
    for a, b in zip(r, c):
        if a >= G and ok[a, b]:
            keep[b] = False
    return keep
