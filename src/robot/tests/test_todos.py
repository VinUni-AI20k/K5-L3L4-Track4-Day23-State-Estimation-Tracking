"""Test từng TODO của nhánh Robot (given, đừng sửa). Chạy một TODO: ``python -m pytest -q tests -k todo3``."""
import numpy as np
import pytest

from robot_lab import solution as S
from robot_lab.world import rotation_homography

H8 = np.hstack([np.eye(4), np.zeros((4, 4))])


# ---------------------------------------------------------------- TODO 1
def test_todo1_cv_1d_matches_hand_calc():
    x, P = S.kf_predict(np.array([0.0, 2.0]), np.diag([1.0, 0.5]), 0.5, 2.0)
    assert np.allclose(x, [1.0, 2.0])
    # P' = F P F^T + Q, Q = sigma^2 [[dt^4/4, dt^3/2], [dt^3/2, dt^2]]
    F = np.array([[1, 0.5], [0, 1]])
    Q = 4.0 * np.array([[0.5 ** 4 / 4, 0.5 ** 3 / 2], [0.5 ** 3 / 2, 0.25]])
    assert np.allclose(P, F @ np.diag([1.0, 0.5]) @ F.T + Q)


def test_todo1_box_state_shape_and_no_mutation():
    x0 = np.array([100.0, 200, 40, 120, 10, -5, 0, 1])
    P0 = np.eye(8)
    x1, P1 = S.kf_predict(x0.copy(), P0.copy(), 0.1, np.array([3.0, 3, 1, 1]))
    assert x1.shape == (8,) and P1.shape == (8, 8)
    assert np.allclose(x1[:4], x0[:4] + 0.1 * x0[4:])
    assert np.allclose(P1, P1.T)
    assert np.all(np.diag(P1) > np.diag(P0))      # predict only adds uncertainty
    assert np.allclose(x0, [100.0, 200, 40, 120, 10, -5, 0, 1])


# ---------------------------------------------------------------- TODO 2
def test_todo2_scalar_example_from_lecture():
    # prediction 10 (variance 4), measurement 12 (variance 1): K = 0.8, x = 11.6, P = 0.8
    x, P, nis = S.kf_update(np.array([10.0, 0.0]), np.diag([4.0, 1.0]), np.array([12.0]),
                            np.array([[1.0]]), np.array([[1.0, 0.0]]))
    assert x[0] == pytest.approx(11.6)
    assert P[0, 0] == pytest.approx(0.8)
    assert nis == pytest.approx(4.0 / 5.0)


def test_todo2_box_update_reduces_uncertainty_and_stays_symmetric():
    rng = np.random.default_rng(0)
    A = rng.normal(size=(8, 8))
    P = A @ A.T + 8 * np.eye(8)
    x = rng.normal(size=8)
    z = H8 @ x + rng.normal(size=4)
    R = np.diag([4.0, 4, 9, 9])
    x1, P1, nis = S.kf_update(x, P, z, R, H8)
    assert np.allclose(P1, P1.T)
    assert np.all(np.linalg.eigvalsh(P1) > 0)
    assert np.trace(P1) < np.trace(P)
    y = z - H8 @ x
    assert nis == pytest.approx(float(y @ np.linalg.solve(H8 @ P @ H8.T + R, y)))


# ---------------------------------------------------------------- TODO 3
def test_todo3_iou_values_and_gate():
    a = np.array([[0.0, 0, 10, 10]])
    b = np.array([[0.0, 0, 10, 10], [5.0, 0, 15, 10], [20.0, 20, 30, 30], [0.0, 0, 10, 1.5]])
    c = S.iou_cost(a, b, min_iou=0.2)
    assert c.shape == (1, 4)
    assert c[0, 0] == pytest.approx(0.0)
    assert c[0, 1] == pytest.approx(1 - 50 / 150)      # IoU 1/3
    assert c[0, 2] == S.INF_COST                       # no overlap
    assert c[0, 3] == S.INF_COST                       # IoU 0.15 < 0.2


def test_todo3_empty_inputs():
    assert S.iou_cost(np.zeros((0, 4)), np.array([[0.0, 0, 1, 1]])).shape == (0, 1)
    assert S.iou_cost(np.array([[0.0, 0, 1, 1]]), np.zeros((0, 4))).shape == (1, 0)


# ---------------------------------------------------------------- TODO 4
def test_todo4_greedy_vs_hungarian_counterexample():
    C = np.array([[1.0, 2.0], [2.0, 100.0]])
    mg, _, _ = S.associate(C, "greedy")
    mh, _, _ = S.associate(C, "hungarian")
    assert mg == [(0, 0), (1, 1)]          # greedy: total 101
    assert mh == [(0, 1), (1, 0)]          # Hungarian: total 4


def test_todo4_gate_and_unmatched_lists():
    C = np.array([[0.1, S.INF_COST, 0.9], [S.INF_COST, S.INF_COST, S.INF_COST]])
    for method in ("greedy", "hungarian"):
        m, ur, uc = S.associate(C, method, max_cost=0.5)
        assert m == [(0, 0)]
        assert ur == [1] and uc == [1, 2]


def test_todo4_rectangular_and_empty():
    m, ur, uc = S.associate(np.zeros((0, 3)), "hungarian")
    assert m == [] and ur == [] and uc == [0, 1, 2]
    m, ur, uc = S.associate(np.array([[0.3], [0.1], [0.2]]), "greedy")
    assert m == [(1, 0)] and ur == [0, 2] and uc == []


# ---------------------------------------------------------------- TODO 5
def _tr(state="tentative", hits=1, tsu=0):
    return {"state": state, "hits": hits, "time_since_update": tsu}


def test_todo5_confirm_after_n_init():
    t = _tr()
    S.lifecycle_step(t, True, n_init=3)
    assert t["state"] == "tentative" and t["hits"] == 2
    S.lifecycle_step(t, True, n_init=3)
    assert t["state"] == "confirmed" and t["hits"] == 3 and t["time_since_update"] == 0


def test_todo5_tentative_dies_on_first_miss_confirmed_survives_max_age():
    assert S.lifecycle_step(_tr(), False)["state"] == "deleted"
    t = _tr("confirmed", 10)
    for _ in range(5):
        S.lifecycle_step(t, False, max_age=5)
    assert t["state"] == "confirmed" and t["time_since_update"] == 5
    S.lifecycle_step(t, False, max_age=5)
    assert t["state"] == "deleted"


def test_todo5_match_resets_age():
    t = _tr("confirmed", 10, 4)
    S.lifecycle_step(t, True)
    assert t["time_since_update"] == 0 and t["state"] == "confirmed"


# ---------------------------------------------------------------- TODO 6
def _cost_from(M):
    M = np.asarray(M, float)
    return lambda tr, de: M[np.ix_(tr, de)] if tr and de else np.zeros((len(tr), len(de)))


def test_todo6_low_score_detection_rescues_occluded_track():
    # track 0 ↔ det 0 (score .9); track 1 only overlaps det 1 (score .3: half-occluded person)
    M = [[0.1, S.INF_COST, 0.9], [S.INF_COST, 0.2, S.INF_COST]]
    m, ut, uh = S.two_stage_associate(_cost_from(M), [0, 1], np.array([0.9, 0.3, 0.05]))
    assert m == [(0, 0), (1, 1)]
    assert ut == [] and uh == []


def test_todo6_second_stage_gate_is_tighter_and_low_dets_never_returned():
    M = [[S.INF_COST, 0.7, S.INF_COST]]            # 0.7 passes stage-1 gate (.8) but not stage-2 (.5)
    m, ut, uh = S.two_stage_associate(_cost_from(M), [0], np.array([0.95, 0.3, 0.2]))
    assert m == [] and ut == [0]
    assert uh == [0]                               # only HIGH dets can start new tracks


def test_todo6_indices_are_original():
    M = np.full((3, 4), S.INF_COST)
    M[2, 3] = 0.1
    m, ut, uh = S.two_stage_associate(_cost_from(M), [2], np.array([0.9, 0.9, 0.9, 0.9]))
    assert m == [(2, 3)] and ut == [] and uh == [0, 1, 2]


# ---------------------------------------------------------------- TODO 7
def _unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def test_todo7_fuse_rules():
    e = _unit([1, 0])
    near = _unit([0.95, 0.312])            # 1 - cos ≈ 0.05
    far = _unit([0, 1])                    # 1 - cos = 1
    iou_c = np.array([[0.4, 0.4, 0.7, S.INF_COST]])
    det = np.vstack([near, far, near, near])
    c = S.fuse_appearance(iou_c, e[None], det, proximity=0.5, app_thresh=0.25)
    assert c[0, 0] == pytest.approx((1 - near @ e) / 2)    # close boxes + similar look → appearance wins
    assert c[0, 1] == pytest.approx(0.4)                   # different look → keep IoU cost
    assert c[0, 2] == pytest.approx(0.7)                   # boxes too far apart → do not trust appearance
    assert c[0, 3] == S.INF_COST                           # gated pairs stay gated


def test_todo7b_ema_update():
    e = S.ema_update(None, np.array([3.0, 4.0]))
    assert np.allclose(e, [0.6, 0.8])
    e2 = S.ema_update(_unit([1, 0]), _unit([0, 1]), alpha=0.9)
    assert np.allclose(e2, _unit([0.9, 0.1]))
    assert np.linalg.norm(e2) == pytest.approx(1.0)


# ---------------------------------------------------------------- TODO 8
def test_todo8_identity_and_rotation():
    x = np.array([640.0, 400, 50, 150, 3, 0, 0, 0])
    assert np.allclose(S.cmc_warp(x, np.eye(3)), x)
    Hm = rotation_homography(0.05)
    y = S.cmc_warp(x, Hm)
    p = Hm @ np.array([640.0, 400, 1])
    assert np.allclose(y[:2], p[:2] / p[2])
    assert abs(y[0] - x[0]) > 25                     # a 0.05 rad turn moves the image ~30 px
    assert np.allclose(y[2:], x[2:])
    assert np.allclose(x, [640.0, 400, 50, 150, 3, 0, 0, 0])   # input untouched


def test_todo8_projective_divide():
    Hm = np.array([[2.0, 0, 0], [0, 2.0, 0], [0, 0, 2.0]])     # same map, scaled
    x = np.array([10.0, 20, 5, 5, 0, 0, 0, 0])
    assert np.allclose(S.cmc_warp(x, Hm)[:2], [10, 20])


# ---------------------------------------------------------------- bonus
def test_bonus_reid_lookup():
    g = [(7, _unit([1, 0])), (9, _unit([0, 1]))]
    try:
        assert S.reid_lookup(g, _unit([0.05, 1]), max_dist=0.15) == 9
        assert S.reid_lookup(g, _unit([1, 1]), max_dist=0.15) is None
        assert S.reid_lookup([], _unit([1, 0])) is None
    except NotImplementedError:
        pytest.skip("bonus chưa làm")


# ---------------------------------------------------------------- stronger checks (full state, correlated prior)
def _corr_prior(n):
    rng = np.random.default_rng(7)
    A = rng.normal(size=(2 * n, 2 * n))
    return rng.normal(size=2 * n), A @ A.T + 0.5 * np.eye(2 * n)


def test_todo1_full_covariance_per_axis_noise():
    n = 2
    x, P = _corr_prior(n)
    x0, P0 = x.copy(), P.copy()
    dt, sig = 0.1, np.array([1.0, 3.0])
    xp, Pp = S.kf_predict(x, P, dt, sig)
    F = np.block([[np.eye(n), dt * np.eye(n)], [np.zeros((n, n)), np.eye(n)]])
    G = np.vstack([0.5 * dt ** 2 * np.eye(n), dt * np.eye(n)])
    assert np.allclose(xp, F @ x0)
    assert np.allclose(Pp, F @ P0 @ F.T + G @ np.diag(sig ** 2) @ G.T)
    assert np.array_equal(x, x0) and np.array_equal(P, P0)          # the arrays you were given are untouched


def test_todo2_velocity_learned_through_correlation():
    n = 2
    x, P = _corr_prior(n)
    H = np.hstack([np.eye(n), np.zeros((n, n))])
    z, R = np.array([1.0, -2.0]), np.diag([0.3, 0.8])
    x0, P0 = x.copy(), P.copy()
    x1, P1, nis = S.kf_update(x, P, z, R, H)
    Sm = H @ P0 @ H.T + R
    K = P0 @ H.T @ np.linalg.inv(Sm)
    assert np.allclose(x1, x0 + K @ (z - H @ x0))                   # velocity moves too, though never measured
    assert np.allclose(P1, (np.eye(2 * n) - K @ H) @ P0)
    assert not np.allclose(x1[n:], x0[n:])
    assert np.array_equal(x, x0) and np.array_equal(P, P0)


def test_todo4_gate_before_hungarian_keeps_most_pairs():
    C = np.array([[0.49, 0.51], [0.0, 0.49]])
    m, ur, uc = S.associate(C, "hungarian", max_cost=0.5)
    assert m == [(0, 0), (1, 1)] and ur == [] and uc == []           # filtering after solving would lose one


def test_todo6_high_score_stage_has_priority():
    M = np.array([[0.30, 0.05]])                                     # the low-score det is closer ...
    cost = lambda tr, de: M[np.ix_(tr, de)] if tr and de else np.zeros((len(tr), len(de)))   # noqa: E731
    m, ut, uh = S.two_stage_associate(cost, [0], np.array([0.9, 0.3]))
    assert m == [(0, 0)] and ut == [] and uh == []                   # ... but stage 1 (high) goes first


def test_todo6_below_low_is_never_used():
    M = np.array([[S.INF_COST, 0.01]])
    cost = lambda tr, de: M[np.ix_(tr, de)] if tr and de else np.zeros((len(tr), len(de)))   # noqa: E731
    m, ut, uh = S.two_stage_associate(cost, [0], np.array([0.9, 0.05]))
    assert m == [] and ut == [0] and uh == [0]


def test_todo7_empty_inputs():
    c = S.fuse_appearance(np.zeros((0, 1)), np.zeros((0, 16)), np.ones((1, 16)) / 4)
    assert c.shape == (0, 1)


def test_todo8_against_independent_rotation():
    # left turn (yaw +0.05 rad): the scene slides RIGHT in the image; centre column moves by f·tan(0.05) ≈ 30 px
    from robot_lab.world import CX, CY, FX, FY
    K = np.array([[FX, 0, CX], [0, FY, CY], [0, 0, 1.0]])
    c, s = np.cos(0.05), np.sin(0.05)
    Hm = K @ np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.linalg.inv(K)
    for u in (640.0, 1200.0):
        x = np.array([u, 400.0, 50, 150, 0, 0, 0, 0])
        y = S.cmc_warp(x, Hm)
        p = Hm @ np.array([u, 400.0, 1.0])
        assert np.allclose(y[:2], p[:2] / p[2]) and y[0] > u
    assert S.cmc_warp(np.array([640.0, 400, 50, 150, 0, 0, 0, 0]), Hm)[0] == pytest.approx(640 + FX * np.tan(0.05), abs=0.01)
