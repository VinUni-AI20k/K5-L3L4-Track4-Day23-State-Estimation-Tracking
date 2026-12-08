"""Kịch bản "Giờ cao điểm" cho Day 23 (given code, viết cho lab, dùng thư viện AV-SIM không sửa).

Đường đô thị 3 làn một chiều, giờ cao điểm: xe ego bò ở làn giữa 6.5–7.5 m/s, 40 s, LiDAR 10 Hz.
Phần lớn dòng xe ở phía trước ego (trong tầm LiDAR phía trước). Quanh ego:

* xe con ở cả ba làn, một xe chuyển làn cắt vào trước ego;
* một **xe buýt** (12 m) ở làn phải dừng đón khách 7 s, cách ego 30–40 m, rồi chạy tiếp: nó che những gì ở sau nó;
* một **xe tải** chạy chậm ở làn trái, hơi trước ego: vật che lâu dài;
* khoảng 10 **xe máy** đi sát vạch chia làn, lượn ngang, vượt nhau; một **cặp xe máy chạy song song**
  cách nhau khoảng 1 m rồi đổi thứ tự (bài toán ghép khó nhất);
* mọi xe tuân theo một luật bám xe đơn giản (``_resolve_traffic``), nên không vật nào xuyên qua vật khác;
* nhiễu: bụi nước sau xe chạy nhanh (detection ma, điểm thấp), clutter ngẫu nhiên, và một cột biển báo
  bên đường mà detector hay nhận nhầm là vật (false positive lặp lại).

Detector LiDAR trả **tâm vật** ``[x, y]`` trong hệ ego (x tiến, y trái), kèm ``score``. Vật bị che
nhiều thì score thấp hoặc mất; vật xa thì nhiễu lớn hơn. Tư thế ego coi như biết chính xác (Day 21),
nên runner đổi detection sang hệ world trước khi đưa cho tracker.

Giao diện giống ``fusion_night`` của AV-SIM (``measurements()``, ``ground_truth()``, ``frame_actors``),
nên ``avsim.replay.estimates_to_log`` vẽ được track của bạn trong trình xem AV-SIM.
"""
from __future__ import annotations

import math

import numpy as np

from avsim.rng import make_rng
from avsim.road import straight_road
from avsim.sensors import LIDAR, SENSOR_INFO, nominal_noise, occlusion_fraction
from avsim.world import Scenario, actor_dict, frenet_script, register

__all__ = ["RushHour", "BIKE", "CAR", "BUS", "sigma_nominal"]

CAR, BIKE, BUS, TRUCK = (4.5, 1.8, 1.5), (1.9, 0.7, 1.4), (12.0, 2.5, 3.2), (8.0, 2.4, 3.0)
LIDAR_RANGE = 55.0


def sigma_nominal(r):
    """Độ lệch chuẩn "datasheet" của tâm vật theo cự ly ``r`` (m). Thực tế lớn hơn khi mưa hoặc bị che."""
    return 0.10 + 0.004 * np.asarray(r, float)


def _weave(road, sc, n, dt, amp, period, phase):
    """Thêm lượn ngang hình sin vào một ActorScript (xe máy lượn trong làn)."""
    t = np.arange(n) * dt
    d = sc.d + amp * np.sin(2 * math.pi * t / period + phase)
    x, y, rp = road.to_xy(sc.s, d)
    sc.x, sc.y, sc.d = x, y, d
    sc.yaw = rp + np.arctan2(np.gradient(d, dt), np.maximum(np.gradient(sc.s, dt), 0.5))
    sc.v = np.hypot(np.gradient(x, dt), np.gradient(y, dt))
    return sc


@register("rush_hour")
class RushHour(Scenario):
    """Giờ cao điểm: nhiều vật, xe máy sát nhau, xe buýt che khuất.

    Args:
        seed: Seed (chọn chi tiết: vị trí, tốc độ, thời điểm, nhiễu).
        duration: Độ dài (s). Mặc định 40.
        density: ``"normal"`` (10 xe máy) hoặc ``"dense"`` (16 xe máy).
        rain: Mưa 0..1 làm tăng nhiễu và bụi nước. Mặc định 0.6.
    """

    dt = 0.1

    def __init__(self, seed: int, duration: float = 40.0, density: str = "normal", rain: float = 0.6, **kw):
        super().__init__(seed, duration=duration, density=density, rain=rain, **kw)
        if density not in ("normal", "dense"):
            raise ValueError("density must be 'normal' or 'dense'")
        self.rain = float(rain)
        self.density = density
        self.n = int(round(duration / self.dt))
        self.road = straight_road(length=900.0, lanes=3, lane_width=3.5)
        self.fault = None
        self._build_actors()
        self._meas = None
        self._truth = None

    # ------------------------------------------------------------------ actors
    def _build_actors(self):
        r = make_rng(self.seed, "rush", "layout")
        u = r.uniform
        road, n, dt = self.road, self.n, self.dt
        L = road.lane_d
        edge = lambda i: (L(i) + L(i + 1)) / 2.0  # noqa: E731  lane boundary between lane i and i+1
        ego_v = u(6.5, 7.5)                       # rush hour: the ego crawls, traffic flows past and ahead
        self.ego_script = frenet_script(road, n, dt, id=0, role="ego", s0=0.0, d0=L(1), v0=ego_v)
        actors = []
        aid = 1
        t_stop = u(9.0, 12.0)
        # brakes at 2.4 m/s^2 (6 m/s -> 0 in 2.5 s), stands for 7 s 30-40 m ahead of the ego, then pulls away
        bus = frenet_script(road, n, dt, id=aid, role="truck", s0=u(40, 50), d0=L(0), v0=6.0,
                            speed_events=[(t_stop, 0.0, 2.4), (t_stop + 2.5 + 7.0, 7.0, 1.0)], size=BUS)
        actors.append(bus)
        aid += 1
        # a slow box truck in the far lane, a little ahead of the ego: a persistent occluder
        actors.append(frenet_script(road, n, dt, id=aid, role="truck", s0=u(14, 22), d0=L(2), v0=ego_v + u(-0.4, 0.2),
                                    size=TRUCK))
        aid += 1
        cars = [(L(1), u(18, 24), u(7.5, 8.5), []), (L(2), u(30, 40), u(8.0, 9.5), []),
                (L(2), u(55, 65), u(7.0, 8.0), []), (L(0), u(5, 12), u(8.0, 9.0), [(u(6, 10), 3.0, L(1))]),
                (L(1), u(45, 55), u(6.5, 7.5), []), (L(0), u(60, 70), u(6.0, 7.0), [])]
        for d0, s0, v0, lev in cars:
            actors.append(frenet_script(road, n, dt, id=aid, role="traffic", s0=s0, d0=d0, v0=v0, lane_events=lev, size=CAR))
            aid += 1
        n_bikes = 10 if self.density == "normal" else 16
        lanes_for_bikes = [edge(0), edge(1), L(0) - 1.0, L(0) + 0.6, edge(0) + 0.4]
        for b in range(n_bikes - 2):
            d0 = lanes_for_bikes[b % len(lanes_for_bikes)] + u(-0.3, 0.3)
            s0 = u(3, 70)
            v0 = u(7.5, 11.0)
            lev = [(u(5, 30), u(2.0, 3.5), d0 + u(-1.8, 1.8))] if r.random() < 0.5 else []
            sp = [(u(5, 30), u(6.0, 13.0), 1.5)] if r.random() < 0.5 else []
            sc = frenet_script(road, n, dt, id=aid, role="target", s0=s0, d0=d0, v0=v0, lane_events=lev,
                               speed_events=sp, size=BIKE)
            actors.append(_weave(road, sc, n, dt, u(0.15, 0.45), u(4.0, 7.0), u(0, 6.28)))
            aid += 1
        # the side-by-side pair: same speed, 1.0-1.2 m apart, then the outer one surges and cuts in front
        s0 = u(10, 18)
        gap = u(1.0, 1.2)
        t_swap = u(14.0, 20.0)
        base = edge(0) + 0.2
        p1 = frenet_script(road, n, dt, id=aid, role="target", s0=s0, d0=base, v0=8.0,
                           speed_events=[(t_swap, 10.0, 2.0), (t_swap + 4.0, 8.0, 2.0)],
                           lane_events=[(t_swap + 1.5, 2.0, base - gap)], size=BIKE)
        p2 = frenet_script(road, n, dt, id=aid + 1, role="target", s0=s0 + u(-0.4, 0.4), d0=base - gap, v0=8.0,
                           lane_events=[(t_swap + 1.5, 2.0, base)], size=BIKE)
        actors += [p1, p2]
        self.pair = (aid, aid + 1)
        self.actors = actors
        self._pair_until = t_swap
        self._resolve_traffic()
        self.sign = (float(u(60, 120)), float(L(0) - 2.6))  # roadside sign at (s, d)
        self.events = [
            {"t": round(t_stop, 2), "label": "Xe buýt dừng đón khách"},
            {"t": round(t_stop + 9.5, 2), "label": "Xe buýt chạy tiếp"},
            {"t": round(t_swap, 2), "label": f"Cặp xe máy {aid}/{aid + 1} đổi thứ tự"},
        ]

    def _resolve_traffic(self, headway=1.0, standstill=1.0, side_margin=0.15):
        """Scripts are independent, so vehicles could drive through each other. Re-time and adjust
        every path with two simple rules, all actors stepped together:

        * longitudinal: never closer than ``standstill + headway * v`` to anyone ahead whose body
          overlaps laterally (brake as hard as needed, accelerate gently);
        * lateral: a sideways move that would touch someone alongside is not made (hold the lane
          position, as a rider would); the script's lateral path resumes when there is room.

        Overlapping start positions are pushed back first."""
        acts = [self.ego_script] + self.actors
        A, n, dt = len(acts), self.n, self.dt
        S = np.stack([np.asarray(a.s, float) for a in acts])
        D = np.stack([np.asarray(a.d, float) for a in acts])
        Lh = np.array([a.length for a in acts]) / 2
        Wh = np.array([a.width for a in acts]) / 2
        vfree = np.gradient(S, dt, axis=1)
        pair_idx = [i for i, a in enumerate(acts) if a.id in getattr(self, "pair", ())]

        def lat_hit(dj, j, dcol):
            return np.abs(dcol - dj) < Wh + Wh[j] + side_margin

        for _ in range(4 * A):                                   # 1. separate overlapping starts
            moved = False
            order = np.argsort(-S[:, 0])
            for a_i, i in enumerate(order):
                for j in order[a_i + 1:]:
                    if abs(D[i, 0] - D[j, 0]) < Wh[i] + Wh[j] + side_margin and S[i, 0] - S[j, 0] < Lh[i] + Lh[j] + standstill:
                        S[j] -= (Lh[i] + Lh[j] + standstill) - (S[i, 0] - S[j, 0]) + 0.5
                        moved = True
            if not moved:
                break
        so = np.zeros_like(S)
        do = np.zeros_like(D)
        so[:, 0], do[:, 0] = S[:, 0], D[:, 0]
        v = np.clip(vfree[:, 0], 0, None)
        for k in range(1, n):                                    # 2. step everyone together
            s_prev, d_prev = so[:, k - 1], do[:, k - 1]
            new_d = d_prev.copy()
            for j in range(A):
                dj = D[j, k]
                if dj != d_prev[j]:
                    alongside = np.abs(s_prev - s_prev[j]) < Lh + Lh[j] + 0.3
                    alongside[j] = False
                    hit_new = alongside & lat_hit(dj, j, d_prev)
                    hit_old = alongside & lat_hit(d_prev[j], j, d_prev)
                    if hit_new.any() and not hit_old.any():
                        dj = d_prev[j]
                new_d[j] = dj
            new_v = np.empty(A)
            for j in range(A):
                want = max(0.0, vfree[j, k])
                ahead = lat_hit(new_d[j], j, new_d) & (s_prev > s_prev[j])
                ahead[j] = False
                if ahead.any():
                    gap = np.min(s_prev[ahead] - s_prev[j] - Lh[ahead] - Lh[j])
                    want = min(want, max(0.0, (gap - standstill) / headway))
                new_v[j] = min(want, v[j] + 3.0 * dt)
            if pair_idx and k * dt < self._pair_until:           # the side-by-side pair rides together
                vp = min(new_v[pair_idx[0]], new_v[pair_idx[1]])
                new_v[pair_idx[0]] = new_v[pair_idx[1]] = vp
            v = new_v
            so[:, k] = s_prev + v * dt
            do[:, k] = new_d
        for a, s_new, d_new in zip(acts, so, do):
            x, y, rp = self.road.to_xy(s_new, d_new)
            a.s, a.d = s_new, d_new
            a.x, a.y = x, y
            a.yaw = rp + np.arctan2(np.gradient(d_new, dt), np.maximum(np.gradient(s_new, dt), 0.5))
            a.v = np.hypot(np.gradient(x, dt), np.gradient(y, dt))

    # ------------------------------------------------------------------ truth
    def _ego_arr(self):
        e = self.ego_script
        t = np.arange(self.n) * self.dt
        yr = np.gradient(np.unwrap(e.yaw), self.dt)
        return np.stack([t, e.x, e.y, e.yaw, e.v, yr], axis=1)

    def ground_truth(self) -> dict:
        """Sự thật ẩn (chỉ dùng để chấm). Cùng khoá với ``fusion_night`` + ``kind`` (car/bike/bus)."""
        if self._truth is None:
            self.measurements()
        return self._truth

    def _truth_arrays(self):
        n, dt = self.n, self.dt
        A = len(self.actors)
        pos = np.stack([np.stack([a.x, a.y], axis=1) for a in self.actors], axis=1)
        vel = np.gradient(pos, dt, axis=0)
        yaw = np.stack([a.yaw for a in self.actors], axis=1)
        ego = self._ego_arr()
        occ = np.zeros((n, A))
        # A roof LiDAR (about 1.9 m) sees over a car to part of what is behind it, so an occluder
        # hides in proportion to its height class: bus 1.0, car 0.55, motorbike 0.25.
        cls = ["bus" if a.length > 6 else "bike" if a.length < 2.5 else "car" for a in self.actors]
        weight = {"bus": 1.0, "car": 0.55, "bike": 0.25}
        for k in range(n):
            ex, ey = ego[k, 1], ego[k, 2]
            boxes = [(a.x[k], a.y[k], a.yaw[k], a.length, a.width) for a in self.actors]
            for j in range(A):
                if math.hypot(boxes[j][0] - ex, boxes[j][1] - ey) > LIDAR_RANGE + 10:
                    continue
                vis = 1.0
                for c_, w_ in weight.items():
                    others = [b for q, b in enumerate(boxes) if q != j and cls[q] == c_]
                    if others:
                        vis *= 1.0 - w_ * occlusion_fraction(ex, ey, boxes[j], others)
                occ[k, j] = 1.0 - vis
        c, s = np.cos(ego[:, 3]), np.sin(ego[:, 3])
        dx, dy = pos[:, :, 0] - ego[:, None, 1], pos[:, :, 1] - ego[:, None, 2]
        lx, ly = c[:, None] * dx + s[:, None] * dy, -s[:, None] * dx + c[:, None] * dy
        scorable = (lx > 2.0) & (lx < 50.0) & (np.abs(ly) < 10.0)
        seen_zone = (lx > -2.0) & (np.hypot(lx, ly) <= LIDAR_RANGE + 5.0)   # where the front LiDAR can return points
        self._seen_zone = seen_zone
        return pos, vel, yaw, ego, occ, scorable

    # ------------------------------------------------------------------ measurements
    def measurements(self) -> dict:
        """Luồng detection LiDAR (cái tracker được thấy), cùng định dạng với ``fusion_night``.

        Returns:
            dict ``dt``, ``n_steps``, ``ego (N, 6)`` ``[t, x, y, yaw, v, yaw_rate]``,
            ``t (M,)``, ``t_arrive (M,)`` (= t, không trễ trong Day 23), ``sensor (M,)`` (0 = lidar),
            ``z (M, 3)`` ``[x, y, nan]`` hệ ego, ``score (M,)``, ``ego_pose (M, 3)``, ``k (M,)`` chỉ số bước.
        """
        if self._meas is not None:
            return self._meas
        pos, vel, yaw, ego, occ, scorable = self._truth_arrays()
        n, dt, A = self.n, self.dt, len(self.actors)
        rain = self.rain
        sx, sy, _ = self.road.to_xy(np.array([self.sign[0]]), np.array([self.sign[1]]))
        rows = []  # (k, x, y, score, actor)
        for k in range(n):
            rng = make_rng(self.seed, "rush", "lidar", k)
            ex, ey, eyaw = ego[k, 1], ego[k, 2], ego[k, 3]
            c, s = math.cos(eyaw), math.sin(eyaw)

            def local(px, py):
                dx, dy = px - ex, py - ey
                return c * dx + s * dy, -s * dx + c * dy

            for j, a in enumerate(self.actors):
                lx, ly = local(pos[k, j, 0], pos[k, j, 1])
                r = math.hypot(lx, ly)
                o = occ[k, j]
                u1, g1, g2, g3 = rng.random(), rng.normal(), rng.normal(), rng.normal()
                if lx <= 1.0 or r > LIDAR_RANGE or o >= 0.75:
                    continue
                bike = a.length < 2.5
                p = float(np.clip(0.97 - 0.004 * r * (1 + 0.5 * rain), 0.5, 0.97)) * (1.0 - o) ** 0.8 * (0.92 if bike else 1.0)
                if u1 > p:
                    continue
                sg = float(sigma_nominal(r)) * (1 + 0.6 * o) * (1 + 0.3 * rain) + (0.05 if bike else 0.0)
                # fewer LiDAR points on far / small / partly hidden objects -> lower score
                sc = 0.25 + 0.70 * (1 - o) - 0.006 * r - (0.12 if bike else 0.0) + 0.07 * g3
                rows.append((k, lx + g1 * sg, ly + g2 * sg, float(np.clip(sc, 0.05, 0.99)), a.id))
            # rain spray behind fast vehicles (low score ghosts)
            for j, a in enumerate(self.actors):
                if a.v[k] < 6.0 or a.length < 2.5:
                    continue
                if rng.random() < 0.06 * (0.5 + rain):
                    back = rng.uniform(1.5, 3.5) + a.length / 2
                    px = pos[k, j, 0] - back * math.cos(yaw[k, j])
                    py = pos[k, j, 1] - back * math.sin(yaw[k, j])
                    lx, ly = local(px, py)
                    if 1.0 < lx < LIDAR_RANGE:
                        rows.append((k, lx + rng.normal(0.3), ly + rng.normal(0.3), float(rng.uniform(0.1, 0.45)), -1))
            # random clutter
            for _ in range(rng.poisson(0.4 * (0.5 + rain))):
                rows.append((k, float(rng.uniform(5, 50)), float(rng.uniform(-9, 9)), float(rng.uniform(0.1, 0.4)), -1))
            # roadside sign: a persistent false positive
            lx, ly = local(sx[0], sy[0])
            if 2.0 < lx < 40 and rng.random() < 0.55:
                rows.append((k, lx + rng.normal(0.15), ly + rng.normal(0.15), float(np.clip(rng.normal(0.08, mu=0.5), 0.1, 0.9)), -2))
        arr = np.array(rows, float).reshape(-1, 5)
        order = np.lexsort((make_rng(self.seed, "rush", "order").random(len(arr)), arr[:, 0]))  # shuffle inside a scan
        arr = arr[order]
        kk = arr[:, 0].astype(int)
        t = kk * dt
        z = np.stack([arr[:, 1], arr[:, 2], np.full(len(arr), np.nan)], axis=1)
        self._meas = {
            "dt": dt, "n_steps": n, "duration": n * dt, "sensors": {"lidar": SENSOR_INFO["lidar"]},
            "noise": {"lidar": nominal_noise()["lidar"]}, "weather": {"night": False, "rain": rain},
            "ego": ego, "t": t, "t_arrive": t.copy(), "sensor": np.full(len(arr), LIDAR, np.int8), "z": z,
            "score": arr[:, 3], "k": kk, "ego_pose": ego[kk][:, 1:4],
        }
        self._truth = {
            "t": ego[:, 0], "ids": np.array([a.id for a in self.actors]), "roles": [a.role for a in self.actors],
            "kind": ["bus" if a.length > 6 else "bike" if a.length < 2.5 else "car" for a in self.actors],
            "dims": np.array([[a.length, a.width, a.height] for a in self.actors]),
            "pos": pos, "vel": vel, "yaw": yaw, "occluded": occ, "scorable": scorable, "visible_any": self._seen_zone, "ego": ego,
            "meas_actor": arr[:, 4].astype(int), "fault": None, "events": self.events, "pair": self.pair,
            "sign_xy": (float(sx[0]), float(sy[0])),
        }
        return self._meas

    # ------------------------------------------------------------------ frames for logs
    def frame_actors(self, k: int):
        return [actor_dict(a, k) for a in self.actors]

    def ego_frame(self, k: int) -> dict:
        e = self._ego_arr()[k]
        return {"x": round(float(e[1]), 3), "y": round(float(e[2]), 3), "yaw": round(float(e[3]), 4), "v": round(float(e[4]), 3),
                "steer": 0.0, "accel": 0.0}
