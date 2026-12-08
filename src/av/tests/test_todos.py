"""Test từng TODO của nhánh AV (given, đừng sửa). Chạy một TODO: ``python -m pytest -q tests -k todo3``."""
import numpy as np
import pytest

from av_lab import solution as S


# ---------------------------------------------------------------- TODO 1
def test_todo1_cv_1d_matches_hand_calc():
    x, P = S.kf_predict(np.array([0.0, 2.0]), np.diag([1.0, 0.5]), 0.5, 2.0)
    assert np.allclose(x, [1.0, 2.0])
    F = np.array([[1, 0.5], [0, 1]])
    Q = 4.0 * np.array([[0.5 ** 4 / 4, 0.5 ** 3 / 2], [0.5 ** 3 / 2, 0.25]])
    assert np.allclose(P, F @ np.diag([1.0, 0.5]) @ F.T + Q)


def test_todo1_tunnel_dead_reckoning():
    # 60 km/h for 10 s with no measurement: position ≈ 166.7 m, uncertainty grows
    x, P = np.array([0.0, 0.0, 60 / 3.6, 0.0]), np.eye(4) * 0.1
    for _ in range(100):
        x, P = S.kf_predict(x, P, 0.1, 0.5)
    assert x[0] == pytest.approx(166.67, abs=0.01)
    assert P[0, 0] > 10                                 # metres of doubt after 10 s blind
    assert np.allclose(P, P.T)


def test_todo1_no_mutation():
    x0, P0 = np.array([1.0, 2, 3, 4]), np.eye(4)
    S.kf_predict(x0, P0, 0.1, 1.0)
    assert np.allclose(x0, [1, 2, 3, 4]) and np.allclose(P0, np.eye(4))


# ---------------------------------------------------------------- TODO 2
def test_todo2_scalar_example_from_lecture():
    x, P, nis = S.kf_update(np.array([10.0, 0.0]), np.diag([4.0, 1.0]), np.array([12.0]),
                            np.array([[1.0]]), np.array([[1.0, 0.0]]))
    assert x[0] == pytest.approx(11.6) and P[0, 0] == pytest.approx(0.8)
    assert nis == pytest.approx(0.8)


def test_todo2_position_update_default_H():
    x = np.array([10.0, 2.0, 8.0, 0.0])
    P = np.diag([1.0, 1.0, 4.0, 4.0])
    x1, P1, nis = S.kf_update(x, P, np.array([11.0, 2.0]), np.eye(2))
    assert x1[0] == pytest.approx(10.5) and x1[1] == pytest.approx(2.0)
    assert P1[0, 0] == pytest.approx(0.5)
    assert nis == pytest.approx(0.5)
    assert np.allclose(P1, P1.T) and np.all(np.linalg.eigvalsh(P1) > 0)


# ---------------------------------------------------------------- TODO 3
def test_todo3_mahalanobis_values_and_gate():
    xs = np.array([[0.0, 0, 5, 0], [10.0, 0, 0, 0]])
    Ps = np.stack([np.diag([1.0, 1, 1, 1]), np.diag([1.0, 1, 1, 1])])
    zs = np.array([[1.0, 0.0], [0.0, 4.0], [10.0, 1.0]])
    Rs = np.stack([np.eye(2)] * 3)
    C = S.mahalanobis_cost(xs, Ps, zs, Rs, gate=9.21)
    assert C.shape == (2, 3)
    assert C[0, 0] == pytest.approx(0.5)          # y=(1,0), S=2I
    assert C[0, 1] == pytest.approx(8.0)          # y=(0,4) → 16/2, inside 9.21
    assert C[1, 2] == pytest.approx(0.5)
    assert C[0, 2] == S.INF_COST and C[1, 0] == S.INF_COST


def test_todo3_uncertain_track_accepts_farther_detection():
    z = np.array([[3.0, 0.0]])
    R = np.eye(2)[None]
    sharp = S.mahalanobis_cost(np.zeros((1, 4)), np.eye(4)[None], z, R)
    loose = S.mahalanobis_cost(np.zeros((1, 4)), (np.eye(4) * 9)[None], z, R)
    assert sharp[0, 0] == pytest.approx(4.5) and loose[0, 0] == pytest.approx(0.9)


def test_todo3_empty():
    assert S.mahalanobis_cost(np.zeros((0, 4)), np.zeros((0, 4, 4)), np.zeros((2, 2)), np.zeros((2, 2, 2))).shape == (0, 2)


# ---------------------------------------------------------------- TODO 4
def test_todo4_greedy_vs_hungarian_counterexample():
    C = np.array([[1.0, 2.0], [2.0, 100.0]])
    assert S.associate(C, "greedy")[0] == [(0, 0), (1, 1)]
    assert S.associate(C, "hungarian")[0] == [(0, 1), (1, 0)]


def test_todo4_gate():
    C = np.array([[0.1, S.INF_COST], [S.INF_COST, S.INF_COST]])
    for method in ("greedy", "hungarian"):
        m, ur, uc = S.associate(C, method)
        assert m == [(0, 0)] and ur == [1] and uc == [1]


# ---------------------------------------------------------------- TODO 5
def test_todo5_lifecycle():
    t = {"state": "tentative", "hits": 1, "time_since_update": 0}
    S.lifecycle_step(t, True, n_init=2)
    assert t["state"] == "confirmed"
    for _ in range(3):
        S.lifecycle_step(t, False, max_age=3)
    assert t["state"] == "confirmed"
    S.lifecycle_step(t, False, max_age=3)
    assert t["state"] == "deleted"
    assert S.lifecycle_step({"state": "tentative", "hits": 1, "time_since_update": 0}, False)["state"] == "deleted"


# ---------------------------------------------------------------- TODO 6
def _cost_from(M):
    M = np.asarray(M, float)
    return lambda tr, de: M[np.ix_(tr, de)] if tr and de else np.zeros((len(tr), len(de)))


def test_todo6_two_stages():
    # track 1 is behind the bus: only a weak return (score .2) is near it
    M = [[0.4, S.INF_COST, S.INF_COST], [S.INF_COST, 3.0, S.INF_COST]]
    m, ut, uh = S.two_stage_associate(_cost_from(M), [0, 1], np.array([0.9, 0.2, 0.7]))
    assert m == [(0, 0), (1, 1)] and ut == [] and uh == [2]


def test_todo6_stage2_gate():
    M = [[S.INF_COST, 7.0]]                       # 7.0 < 9.21 but > 5.99
    m, ut, uh = S.two_stage_associate(_cost_from(M), [0], np.array([0.9, 0.3]))
    assert m == [] and ut == [0] and uh == [0]


# ---------------------------------------------------------------- TODO 7
def test_todo7_consistent_filter():
    v = np.random.default_rng(1).chisquare(2, 20000)
    r = S.nis_check(v, 2)
    assert r["mean"] == pytest.approx(2.0, abs=0.05)
    assert r["frac_in_95"] == pytest.approx(0.95, abs=0.01)
    assert r["verdict"] == "consistent"


def test_todo7_over_and_under_confident():
    v = np.random.default_rng(2).chisquare(2, 5000)
    assert S.nis_check(3 * v, 2)["verdict"] == "overconfident"      # true noise 3x what the filter thinks
    assert S.nis_check(0.3 * v, 2)["verdict"] == "underconfident"
    assert S.nis_check(np.random.default_rng(3).chisquare(4, 5000), 4)["verdict"] == "consistent"


def test_todo7_empty():
    r = S.nis_check([], 2)
    assert r["verdict"] == "no data" and np.isnan(r["mean"])


# ---------------------------------------------------------------- bonus
def test_bonus_oru_follows_virtual_trajectory():
    x_last, P_last = np.array([0.0, 0, 10, 0]), np.diag([0.1, 0.1, 4, 4])
    z0, z1, R = np.array([0.0, 0.0]), np.array([4.0, 0.6]), np.eye(2) * 0.04
    try:
        x, P = S.oru_reupdate(x_last, P_last, z0, z1, 3, 0.1, 1.0, R)
    except NotImplementedError:
        pytest.skip("bonus chưa làm")
    xr, Pr = x_last, P_last
    for i in (1, 2, 3):                         # same definition, written out
        xr, Pr = S.kf_predict(xr, Pr, 0.1, 1.0)
        xr, Pr, _ = S.kf_update(xr, Pr, z0 + (z1 - z0) * i / 3, R)
    assert np.allclose(x, xr) and np.allclose(P, Pr)
    coast, _ = S.kf_predict(*S.kf_predict(*S.kf_predict(x_last, P_last, 0.1, 1.0), 0.1, 1.0), 0.1, 1.0)
    assert np.linalg.norm(x[:2] - z1) < np.linalg.norm(coast[:2] - z1)   # closer to where the car really is
    assert x[3] > 0.5                                                    # learned the sideways motion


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


def test_todo3_rotated_covariance_and_per_detection_R():
    th = 0.6
    Rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    Pxy = Rot @ np.diag([4.0, 0.25]) @ Rot.T                         # long, thin, rotated ellipse
    Ps = np.zeros((1, 4, 4))
    Ps[0, :2, :2], Ps[0, 2:, 2:] = Pxy, np.eye(2)
    zs = np.array([[1.5, 1.0], [1.5, -1.0]])
    Rs = np.stack([np.eye(2) * 0.1, np.eye(2) * 0.5])
    C = S.mahalanobis_cost(np.zeros((1, 4)), Ps, zs, Rs, gate=50.0)
    for j in range(2):
        y = zs[j]
        assert C[0, j] == pytest.approx(float(y @ np.linalg.solve(Pxy + Rs[j], y)))
    assert C[0, 0] < C[0, 1]                                         # along the ellipse is "closer" than across


def test_bonus_oru_fixed_values():
    try:
        x, P = S.oru_reupdate(np.array([0.0, 0, 10, 0]), np.diag([0.1, 0.1, 4, 4]), np.array([0.0, 0.0]),
                              np.array([4.0, 0.6]), 3, 0.1, 1.0, np.eye(2) * 0.04)
    except NotImplementedError:
        pytest.skip("bonus chưa làm")
    assert np.allclose(x, [3.9070055902, 0.5442033541, 12.5825980022, 1.5495588013], atol=1e-6)
    assert np.allclose(np.diag(P), [0.0256263694, 0.0256263694, 0.9180477719, 0.9180477719], atol=1e-6)
