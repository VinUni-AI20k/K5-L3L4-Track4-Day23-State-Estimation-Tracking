"""Tìm các lần một vật thật đổi ID (given code, dùng cho lệnh ``diagnose``)."""
from __future__ import annotations

import numpy as np

from .assign import linear_sum_assignment


def id_changes(gt_ids, tr_ids, sims, threshold=0.5):
    """Mỗi khung ghép gt ↔ track bằng Hungarian trên similarity, chỉ xét cặp ≥ ``threshold``.

    Đây là công cụ chẩn đoán, gần với cách CLEAR-MOT đếm IDSW nhưng đơn giản hơn (không ưu tiên giữ
    cặp của khung trước), nên số lần đổi ID ở đây có thể khác cột IDSW một chút.

    Returns:
        ``(events, n_frag)``: ``events`` là list ``(frame, gt_id, old_track, new_track, gap)``,
        ``gap`` = số khung từ lần cuối vật đó được ghép với một track. ``n_frag`` = số lần một vật
        đang được theo dõi thì mất (không còn track nào khớp).
    """
    last, last_k, tracked = {}, {}, set()
    events, n_frag = [], 0
    for k, (g, t, s) in enumerate(zip(gt_ids, tr_ids, sims)):
        g = np.asarray(g, int)
        t = np.asarray(t, int)
        now = set()
        if len(g) and len(t):
            s = np.asarray(s, float)
            ok = s >= threshold
            r, c = linear_sum_assignment(-np.where(ok, s, 0.0))     # gate first, then match
            for i, j in zip(r, c):
                if not ok[i, j]:
                    continue
                gid, tid = int(g[i]), int(t[j])
                now.add(gid)
                if gid in last and last[gid] != tid:
                    events.append((k, gid, last[gid], tid, k - last_k[gid]))
                last[gid], last_k[gid] = tid, k
        n_frag += len(tracked - now & set(int(x) for x in g))
        tracked = now
    return events, n_frag
