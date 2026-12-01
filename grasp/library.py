"""
물체 종류 기준표 (2026-11-18, 눌러 보기 -> 종류 판별 -> 잡기)

config/object_library.json:
  종류마다 press_k (위에서 누를 때 실효 강성, N/m, 그리퍼 끝 z 기준), grip_k (잡을 때 실효 강성, 턱 닫힘 거리 기준),
  f_target (잡을 때 목표 힘, 단단할수록 크게)
판별: 측정한 누르기 강성과 로그 거리로 가장 가까운 종류 (경계 = 이웃 종류 press_k의 기하 평균)

보정 (시뮬레이션, 노이즈 없음): python grasp/library.py
  press_k: data/render/<level>_press_slow/fast.npz에 힌지 맞춤 평균
  grip_k:  grasp/eval_grip.trial(level, 'stiff', 노이즈 0)의 판단 시점 추정 강성
실물에서는 같은 절차를 실물 물체로 한 번 해서 표를 다시 만들어야 함
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import json  # noqa: E402

import numpy as np  # noqa: E402

PATH = os.path.join(ROOT, "config", "object_library.json")
F_TARGET = {"soft": 0.20, "medium": 0.35, "hard": 0.55}  # N, 15g 들기엔 0.08N 이상이면 충분, 단단할수록 크게 (0.3/0.5/0.8보다 덜 찌그러짐, 들기 15/15)


def load():
    return json.load(open(PATH, encoding="utf-8"))["objects"]


def classify(k_press, lib=None):
    """반환 (종류 이름, 기준표 항목, 확신도 0~1: 가장 가까운 경계에서 얼마나 떨어졌는지)"""
    lib = lib or load()
    names = sorted(lib, key=lambda n: lib[n]["press_k"])
    lk = np.log(max(k_press, 1e-6))
    centers = np.log([lib[n]["press_k"] for n in names])
    i = int(np.argmin(np.abs(centers - lk)))
    # 확신도: 이웃 경계까지 거리 / 이웃 중심까지 반 거리
    half = [abs(centers[j] - centers[i]) / 2 for j in (i - 1, i + 1) if 0 <= j < len(names)]
    conf = float(np.clip(1 - abs(lk - centers[i]) / min(half), 0, 1)) if half else 1.0
    return names[i], lib[names[i]], conf


def calibrate():
    from grasp import eval_grip as E
    from grasp.stiffness import hinge_fit
    out = {}
    for lv in ("soft", "medium", "hard"):
        ks = []
        for sc in ("press_slow", "press_fast"):
            Z = np.load(os.path.join(ROOT, "data", "render", f"{lv}_{sc}.npz"))
            ks.append(hinge_fit(-Z["tip"][:, 2], Z["F"][:, 2], min_in=20)[0])
        r = E.trial(lv, "stiff", 0.0, 0)
        out[lv] = dict(press_k=float(np.mean(ks)), grip_k=float(r["k"]), f_target=F_TARGET[lv])
        print(f"{lv:6s} 누르기 강성 {out[lv]['press_k']:6.0f} N/m, 잡기 강성 {out[lv]['grip_k']:5.0f} N/m, 목표 힘 {F_TARGET[lv]} N")
    json.dump({"note": "grasp/library.py로 시뮬레이션(노이즈 없음)에서 보정. 실물이면 실물 물체로 다시 보정", "objects": out},
              open(PATH, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("저장:", os.path.relpath(PATH, ROOT))


if __name__ == "__main__":
    calibrate()
