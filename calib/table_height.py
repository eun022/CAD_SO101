"""실물 받침대(또는 책상) 윗면 높이 확인 (로봇 받침 기준, MuJoCo 좌표 z) - 읽기 전용, 토크 꺼짐 유지.
사용법: python calib/table_height.py [--port COM10] [--sec 20] [--save]

손으로 팔을 잡고 고정 턱 끝(조종 기준점)을 받침대 윗면 여러 곳에 1~2초씩 댐.
실물 관절각 -> MuJoCo 정운동학으로 고정 턱 끝 높이를 계산해, 낮은 곳에 머문 구간(= 윗면에 댄 순간)의 높이를 봄.
config/so101_real.json의 platform.height_m(줄자 실측)와 비교해 출력. --save면 잰 값으로 height_m을 바꿈
(관절 캘리브레이션 오차까지 반영된 높이라 시뮬레이션과 실물 접촉 높이가 더 잘 맞음).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import argparse
import json
import time

import mujoco
import numpy as np

from real.bus import REAL_CFG, SO101Bus, find_port

FIXED_JAW_TIP = (-0.0095, -0.0002, -0.1045)   # teleop/run.py와 같은 조종 기준점 (고정 턱 끝)
STILL_SPEED = 0.01    # m/s, 이보다 느리면 '대고 있음'
STILL_T = 0.5         # s, 이만큼 머문 구간만 접촉으로 봄
LOW_BAND = 0.015      # m, 가장 낮은 곳에서 이 안쪽에 머문 구간만 책상으로 봄 (공중에 멈춘 순간 제외)

ap = argparse.ArgumentParser()
ap.add_argument("--port", default=None)
ap.add_argument("--sec", type=float, default=20.0)
ap.add_argument("--save", action="store_true")
a = ap.parse_args()
port = a.port or find_port()

m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "models", "so101_scene_1khz.xml"))
d = mujoco.MjData(m)
tip = m.site("gripperframe").id
m.site_pos[tip] = FIXED_JAW_TIP

bus = SO101Bus(port)
bus.torque_off_all()
print(f"포트 {port}, 토크 꺼짐. {a.sec:.0f}초 동안 고정 턱 끝을 받침대 윗면 여러 곳(앞/옆/가까이/멀리)에 1~2초씩 대 주세요.")

ts, ps = [], []
t0 = time.perf_counter()
t_print = 0.0
while (t := time.perf_counter() - t0) < a.sec:
    q = bus.read_q()
    if np.all(np.isfinite(q)):
        d.qpos[:6] = q
        mujoco.mj_kinematics(m, d)
        p = d.site_xpos[tip].copy()
        ts.append(t); ps.append(p)
        if t - t_print > 0.5:
            t_print = t
            print(f"  {t:5.1f}s  끝 x {p[0]*100:6.1f}  y {p[1]*100:6.1f}  z {p[2]*100:6.1f} cm")
    time.sleep(0.01)

ts, ps = np.array(ts), np.array(ps)
if len(ts) < 20:
    raise SystemExit("읽은 값이 너무 적습니다. 포트/연결을 확인하세요.")
v = np.r_[0, np.linalg.norm(np.diff(ps, axis=0), axis=1) / np.maximum(np.diff(ts), 1e-3)]
still = v < STILL_SPEED
zmin = ps[:, 2].min()
# 멈춰 있고 낮은 구간을 연속 덩어리로 묶음
segs, i = [], 0
while i < len(ts):
    if still[i] and ps[i, 2] < zmin + LOW_BAND:
        j = i
        while j + 1 < len(ts) and still[j + 1] and ps[j + 1, 2] < zmin + LOW_BAND:
            j += 1
        if ts[j] - ts[i] >= STILL_T:
            segs.append((i, j))
        i = j + 1
    else:
        i += 1
if not segs:
    raise SystemExit(f"윗면에 댄 구간을 못 찾았습니다 (가장 낮은 끝 z {zmin*100:.1f}cm). 끝을 0.5초 이상 대고 다시 실행하세요.")

print("\n댄 곳:")
zs = []
for i, j in segs:
    p = ps[i:j + 1].mean(axis=0)
    zs.append(p[2])
    print(f"  x {p[0]*100:5.1f}  y {p[1]*100:5.1f} cm  ->  z {p[2]*100:5.2f} cm  ({ts[j]-ts[i]:.1f}s)")
zs = np.array(zs)
top_z = float(np.median(zs))
print(f"\n잰 윗면 높이 = {top_z*100:.2f} cm (곳별 차이 {np.ptp(zs)*1000:.1f} mm)")
if np.ptp(zs) > 0.015:
    print("주의: 곳마다 1.5cm 넘게 다름 -> 윗면이 기울었거나, 끝이 아닌 다른 부위(손목 카메라 등)가 닿았을 수 있음")

cfg = json.load(open(REAL_CFG, encoding="utf-8")) if os.path.exists(REAL_CFG) else {}
pf = cfg.get("platform")
if pf:
    print(f"설정(줄자) 높이 = {pf['height_m']*100:.2f} cm -> 차이 {(top_z - pf['height_m'])*1000:+.1f} mm")
if a.save:
    if not pf:
        raise SystemExit("config/so101_real.json에 platform이 없어 저장하지 않음")
    pf["height_m"] = round(top_z, 4)
    pf["_measured"] = (f"{time.strftime('%Y-%m-%d')} calib/table_height.py: 고정 턱 끝을 {len(zs)}곳에 대어 측정 "
                       f"(곳별 {', '.join(f'{z*100:.1f}' for z in zs)} cm)")
    json.dump(cfg, open(REAL_CFG, "w", encoding="utf-8"), ensure_ascii=False, indent=4)
    print(f"저장: {REAL_CFG} platform.height_m = {top_z*100:.2f} cm")
else:
    print("설정은 그대로 (잰 값으로 바꾸려면 --save)")
