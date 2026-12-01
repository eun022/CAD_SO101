"""
눌러 보기 -> 종류 판별 -> 잡기 평가 (cad2026, 2026-11-18)

(a) 판별 정확도: 누르기 데이터(data/render/<level>_<press_slow|press_fast|tap>.npz)에 60Hz + 노이즈 + 33ms 지연
    -> StiffnessEstimator (가장 긴 접촉 구간의 k) -> grasp.library.classify
(b) 잡기: 큐브마다 노이즈 섞인 누르기 한 번(press_slow)으로 판별 -> 그 종류의 잡기 설정(prior)으로 grasp/eval_grip.trial
    vs 판별 없이 잡으면서 추정 (같은 닫기 속도 기본값)
결과: 표 출력, data/grasp/probe_results.csv
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import csv  # noqa: E402
from concurrent.futures import ProcessPoolExecutor  # noqa: E402

import numpy as np  # noqa: E402

LEVELS = ("soft", "medium", "hard")
SIGMAS = (0.3, 0.5, 0.7)


def probe(level, scen, sigma, seed):
    from grasp import eval_stiffness as ES
    from grasp.library import classify
    _, _, _, t, p, f = ES.load(os.path.join(ROOT, "data", "render", f"{level}_{scen}.npz"))
    eps = [e for e in ES.run_one(t, p, f, sigma, 1000 * seed + 11) if e["k"] is not None]
    if not eps:
        return None, None
    k = max(eps, key=lambda e: e["n"])["k"]
    return classify(k)[0], k


def job_a(a):
    level, scen, sigma, seed = a
    cls, k = probe(level, scen, sigma, seed)
    return dict(part="a", level=level, scenario=scen, sigma=sigma, seed=seed, cls=cls, k=k)


def job_b(a):
    level, sigma, seed, use_prior = a
    from grasp import eval_grip as E
    from grasp.library import load
    cls = None
    prior = None
    if use_prior:
        cls, _ = probe(level, "press_slow", sigma, seed)
        if cls is not None:
            e = load()[cls]
            prior = (e["grip_k"], e["f_target"], cls)
    from grasp import grip_control as GC
    GC.GripController.RATE = 0.2  # 텔레오퍼레이션 기본값과 같게
    r = E.trial(level, "stiff", sigma, seed, prior=prior)
    return dict(part="b", level=level, sigma=sigma, seed=seed, prior=use_prior, cls=cls,
                max_pad=r["max_pad_mm"], f_hold=r["f_hold"], lifted=bool(r["lifted"]), slip=r["slip_mm"])


def main():
    ja = [(lv, sc, s, sd) for lv in LEVELS for sc in ("press_slow", "press_fast", "tap") for s in SIGMAS for sd in range(20)]
    jb = [(lv, s, sd, up) for lv in LEVELS for s in SIGMAS for sd in range(5) for up in (False, True)]
    with ProcessPoolExecutor(max_workers=min(15, os.cpu_count() or 4)) as ex:
        A = list(ex.map(job_a, ja))
        B = list(ex.map(job_b, jb))
    with open(os.path.join(ROOT, "data", "grasp", "probe_results.csv"), "w", newline="", encoding="utf-8") as fh:
        cols = sorted({k for r in A + B for k in r})
        w = csv.DictWriter(fh, cols)
        w.writeheader()
        w.writerows(A + B)
    print("(a) 누르기 한 번으로 종류 판별 정확도 (시드 20)")
    print(f"{'실제':7s} {'누르는 방식':11s} | " + " | ".join(f"노이즈 {s}N" for s in SIGMAS))
    for lv in LEVELS:
        for sc in ("press_slow", "press_fast", "tap"):
            cells = []
            for s in SIGMAS:
                R = [r for r in A if r["level"] == lv and r["scenario"] == sc and r["sigma"] == s]
                ok = sum(r["cls"] == lv for r in R)
                wrong = {}
                for r in R:
                    if r["cls"] != lv:
                        wrong[r["cls"]] = wrong.get(r["cls"], 0) + 1
                cells.append(f"{ok:2d}/20" + (" (" + ",".join(f"{k}{v}" for k, v in wrong.items()) + ")" if wrong else ""))
            print(f"{lv:7s} {sc:11s} | " + " | ".join(f"{c:18s}" for c in cells))
    print("\n(b) 잡기: 판별 없이(잡으면서 추정) vs 눌러 보고 판별한 뒤 (시드 5, 닫기 0.2 rad/s)")
    print(f"{'큐브':7s} {'노이즈':>5s} | {'가장 깊은 패드 (추정 / 판별)':>26s} | {'유지 힘':>14s} | {'들기':>9s} | 판별 결과")
    for lv in LEVELS:
        for s in SIGMAS:
            R0 = [r for r in B if r["level"] == lv and r["sigma"] == s and not r["prior"]]
            R1 = [r for r in B if r["level"] == lv and r["sigma"] == s and r["prior"]]
            m = lambda R, k: np.mean([r[k] for r in R])  # noqa: E731
            cls = ",".join(str(r["cls"]) for r in R1)
            print(f"{lv:7s} {s:5.1f} | {m(R0,'max_pad'):10.2f}mm -> {m(R1,'max_pad'):5.2f}mm      | "
                  f"{m(R0,'f_hold'):4.2f} -> {m(R1,'f_hold'):4.2f}N | {sum(r['lifted'] for r in R0)}/5 -> {sum(r['lifted'] for r in R1)}/5 | {cls}")


if __name__ == "__main__":
    main()
