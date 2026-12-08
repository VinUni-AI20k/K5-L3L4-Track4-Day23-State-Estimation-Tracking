"""Bộ kiểm bài nộp dùng chung (given code). FAIL = lỗi hiện vật / test / tái lập. WARN = chỉ số chưa đạt ngưỡng."""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
import json
import math
import subprocess
import sys
from pathlib import Path

from .lab import Lab, check_mssv, mean_metrics, seeds_for, sha12

ROOT = Path(__file__).resolve().parents[2]          # repo root (src/..)


class Report:
    def __init__(self):
        self.fails, self.warns, self.oks = [], [], []

    def ok(self, m):
        self.oks.append(m)
        print(f"  OK    {m}")

    def warn(self, m):
        self.warns.append(m)
        print(f"  WARN  {m}")

    def fail(self, m):
        self.fails.append(m)
        print(f"  FAIL  {m}")


TEXT_SUFFIX = {".py", ".md", ".json", ".txt", ".csv", ".html", ".js", ".css", ""}


def file_sha(p: Path) -> str:
    """sha256 of a file; text files are hashed with LF line endings so a CRLF checkout (Windows) still matches."""
    b = p.read_bytes()
    if p.suffix in TEXT_SUFFIX:
        b = b.replace(b"\r\n", b"\n")
    return hashlib.sha256(b).hexdigest()


def check_locked(rep: Report, branch: str, manifest=None):
    man = Path(manifest) if manifest else ROOT / "LOCKED.sha256"
    if not man.exists():
        rep.fail(f"không thấy {man.name}: không kiểm được tệp given (đừng xoá tệp này)")
        return
    lines = [ln for ln in man.read_text(encoding="utf-8-sig").splitlines() if ln.strip() and not ln.startswith("#")]
    if len(lines) < 20:
        rep.fail(f"{man.name} chỉ có {len(lines)} dòng: tệp bị sửa")
        return
    bad = []
    for line in lines:
        digest, rel = line.split(maxsplit=1)
        if not (rel.startswith(f"src/{branch}/") or rel.startswith("src/day23_common/")):
            continue
        p = ROOT / rel
        if not p.exists() or file_sha(p) != digest:
            bad.append(rel)
    if bad:
        rep.fail(f"tệp given bị sửa hoặc thiếu: {', '.join(bad[:6])}{' …' if len(bad) > 6 else ''}")
    else:
        rep.ok("tệp given (runner, tracker, mô phỏng, test, metric) khớp bản gốc")


def run_tests(rep: Report, here: Path):
    env = {**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"], cwd=here,
                       capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    tail = (r.stdout.strip().splitlines() or ["(không có đầu ra)"])[-1]
    if r.returncode == 0:
        rep.ok(f"pytest: {tail}")
    else:
        rep.fail(f"pytest: {tail}. Chạy: python -m pytest -q tests")


def check_order(rep: Report, lab: Lab, names):
    runs = lab.runs()
    if not runs:
        rep.fail("thiếu results/runs.csv")
        return
    for name in names:
        exp = [i for i, r in enumerate(runs) if r["command"] == name and r["outcome"].startswith("ok")]
        pre = [i for i, r in enumerate(runs) if r["command"] == f"predict {name}" and r["outcome"].startswith("ok")]
        if not exp:
            continue
        if not pre or pre[0] > exp[0]:
            rep.fail(f"dự đoán {name} không đứng trước lần chạy {name} đầu tiên trong runs.csv")
        else:
            rep.ok(f"dự đoán {name} ghi trước lần chạy đầu ({len(exp)} lần chạy)")


def close(a, b, tol=1e-4):
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, str) or isinstance(b, str):
        return a == b
    if isinstance(a, float) and math.isnan(a):
        return isinstance(b, float) and math.isnan(b)
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))


COUNT_KEYS = {"TP", "FN", "FP", "IDSW", "Frag", "GT", "MT", "PT", "ML", "gt_tracks", "IDTP", "IDFN", "IDFP", "n_tracks"}


def drift_ok(k, a, b):
    """Small numeric drift between machines (BLAS / CPU) that can flip one rare association."""
    try:
        a, b = float(a), float(b)
    except (TypeError, ValueError):
        return False
    return abs(a - b) <= (2.0 if k in COUNT_KEYS else 0.002 if abs(b) <= 1.5 else 0.01 * abs(b))


def rerun(rep: Report, lab: Lab, res: dict, names):
    for name in names:
        if name not in res:
            continue
        stored = res[name]
        out = lab.run_experiment(res, name, quiet=True)
        diffs, small = [], []
        for split in ("tuning_means", "eval_means"):
            for label, m in stored[split].items():
                new = out[split].get(label)
                if new is None:
                    diffs.append(f"{label}: không còn trong bản chạy lại")
                    continue
                for k, v in m.items():
                    if not close(new.get(k), v):
                        (small if drift_ok(k, new.get(k), v) else diffs).append(f"{label} {k}: nộp {v} ≠ chạy lại {new.get(k)}")
        if out["chosen"] != stored["chosen"]:
            diffs.append(f"cấu hình chọn: nộp {stored['chosen']} ≠ chạy lại {out['chosen']}")
        if diffs:
            rep.fail(f"{name} không tái lập được: {diffs[0]}" + (f" (+{len(diffs) - 1} chỗ khác)" if len(diffs) > 1 else ""))
        elif small:
            rep.warn(f"{name} lệch rất nhỏ khi chạy lại ({len(small)} số, ví dụ {small[0]}): thường do khác máy / thư viện số học; "
                     "ghi platform (python, numpy, hệ điều hành) trong báo cáo")
        else:
            rep.ok(f"{name} tái lập khớp ({len(stored['tuning_means'])} cấu hình)")
    fin = (res.get("D") or {}).get("final")
    if fin:
        try:
            cfg = lab.a.Config(**{**res["C"]["chosen_config"], **fin["overrides"]})
            dens = lab.a.DENSITIES[0]
            mm = mean_metrics([lab.evaluate(cfg, x, dens) for x in res["seeds"]["eval"]])
            k = f"{fin['label']}|eval|{dens}"
            if k in fin["means"] and close(mm.get("HOTA"), fin["means"][k].get("HOTA")):
                rep.ok("D --final tái lập khớp (HOTA eval)")
            elif k in fin["means"] and drift_ok("HOTA", mm.get("HOTA"), fin["means"][k].get("HOTA")):
                rep.warn("D --final lệch rất nhỏ khi chạy lại (khác máy)")
            else:
                rep.fail("D --final không tái lập được (HOTA eval)")
        except Exception as e:  # noqa: BLE001
            rep.fail(f"D không chạy lại được: {type(e).__name__}: {e}")


def csv_rows(p: Path) -> int:
    try:
        with p.open(encoding="utf-8-sig", newline="") as f:
            return sum(1 for _ in csv.DictReader(f))
    except OSError:
        return -1


def main(adapter, thresholds: dict, argv=None):
    ap = argparse.ArgumentParser(description=f"Day 23 · bộ kiểm nhánh {adapter.BRANCH}")
    ap.add_argument("--mssv", required=True)
    ap.add_argument("--rerun", action="store_true", help="chạy lại A-C (và D) để so khớp từng số (vài phút)")
    ap.add_argument("--no-tests", action="store_true")
    ap.add_argument("--manifest", help="(Coach) LOCKED.sha256 của bản phát hành, thay cho tệp trong repo")
    a = ap.parse_args(argv)
    mssv = check_mssv(a.mssv)
    lab = Lab(adapter)
    here = lab.here
    rep = Report()
    names = list(adapter.EXPERIMENTS)
    print(f"Day 23 · verify · nhánh {adapter.BRANCH} · MSSV {mssv}")

    print("1. Code")
    check_locked(rep, adapter.BRANCH, a.manifest)
    if not a.no_tests:
        run_tests(rep, here)
    smoke = adapter.todo_smoke()
    todo_bad = [k for k, v in smoke.items() if v != "ok"]
    (rep.fail(f"TODO chưa xong: {', '.join(todo_bad)}") if todo_bad else rep.ok(f"{len(smoke)} TODO gọi được"))

    print("2. Kết quả")
    if not lab.res_path.exists():
        rep.fail("thiếu results.json: chạy run_lab.py predict/A/B/C")
        return finish(rep)
    res = json.loads(lab.res_path.read_text(encoding="utf-8"))
    if res.get("mssv") != mssv or res.get("seeds") != seeds_for(mssv, adapter.BRANCH):
        rep.fail("results.json không khớp MSSV hoặc seed")
        return finish(rep)
    rep.ok("MSSV và seed khớp")
    missing = [n for n in names if n not in res]
    (rep.fail(f"chưa chạy: {', '.join(missing)}") if missing else rep.ok(f"đủ thí nghiệm {', '.join(names)}"))
    from .lab import N_EVAL, N_TUNE
    for n in names:
        if n not in res:
            continue
        spec = adapter.EXPERIMENTS[n]
        want = len(spec["grid"]) * N_TUNE + len(res[n].get("eval_means", {})) * N_EVAL
        got = csv_rows(here / "results" / f"{n}.csv")
        if got != want:
            rep.fail(f"results/{n}.csv có {max(got, 0)} dòng, cần {want} (tệp thiếu hoặc bị sửa)")
        if set(res[n].get("tuning_means", {})) != {g[0] for g in spec["grid"]}:
            rep.fail(f"{n}: danh sách cấu hình trong results.json không khớp lưới của runner")
    for n in names + ["D"]:
        p = res.get("predictions", {}).get(n)
        if n in res and (not p or len(p.get("text", "")) < 40 or p.get("sha") != sha12(p.get("text", ""))):
            rep.fail(f"dự đoán {n} thiếu, quá ngắn hoặc bị sửa tay")
    check_order(rep, lab, names + ["D"])
    for n in names:
        if n in res and not any(r["command"] == n and r["outcome"].startswith("ok") for r in lab.runs()):
            rep.fail(f"runs.csv không có lần chạy {n} nào: tệp bị sửa hoặc thiếu")
    sol = lab.solution_sha()
    stale = [n for n in names if n in res and res[n].get("solution_sha") != sol]
    if stale:
        rep.warn(f"solution.py đã đổi sau khi chạy {', '.join(stale)}: dùng --rerun để chứng minh số vẫn khớp")
    D = res.get("D") or {}
    if not D.get("tuning_runs"):
        rep.warn("chưa có thí nghiệm D (mở)")
    elif not D.get("final"):
        rep.warn("D chưa chạy --final (eval một lần cho thay đổi bạn chọn)")
    elif csv_rows(here / "results" / "D.csv") != 2 * len(adapter.DENSITIES) * N_EVAL:
        rep.fail("results/D.csv thiếu dòng hoặc bị sửa")
    if not (here / "results" / "diagnose_tuning.csv").exists():
        rep.warn("chưa chạy diagnose (results/diagnose_tuning.csv): báo cáo mục 5 cần nó")

    print("3. Ngưỡng (WARN, không phải FAIL)")
    last = next((n for n in reversed(names) if n in res), None)
    if last:
        ev = res[last]["eval_means"].get(res[last]["chosen"], {})
        for k, (op, v) in thresholds.items():
            got = ev.get(k)
            okv = got is not None and (got >= v if op == ">=" else got <= v)
            (rep.ok if okv else rep.warn)(f"{k} eval của cấu hình chọn ở {last} = {got} (ngưỡng {op} {v})")

    print("4. Báo cáo")
    rdir = ROOT / "report" / "individual"
    found = sorted(rdir.glob(f"{mssv}_*.md")) if rdir.exists() else []
    if not found:
        rep.fail(f"thiếu report/individual/{mssv}_HoTen.md")
    else:
        txt = found[0].read_text(encoding="utf-8-sig")
        todo_left = txt.count("<!-- điền -->")
        if len(txt.strip()) < 1500:
            rep.fail(f"báo cáo {found[0].name} gần như trống ({len(txt.strip())} ký tự)")
        elif todo_left:
            rep.warn(f"báo cáo còn {todo_left} chỗ '<!-- điền -->'")
        else:
            rep.ok(f"báo cáo {found[0].name}")

    if a.rerun:
        print("5. Chạy lại (tái lập)")
        rerun(rep, lab, res, names)
    else:
        print("5. Bỏ qua chạy lại. Trước khi nộp: python verify.py --mssv MSSV --rerun")
    return finish(rep)


def finish(rep: Report) -> int:
    print(f"\nKết quả: {len(rep.fails)} FAIL · {len(rep.warns)} WARN · {len(rep.oks)} OK")
    if rep.fails:
        print("Sửa mọi dòng FAIL trước khi nộp.")
    return 1 if rep.fails else 0
