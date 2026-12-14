"""그리퍼만 써서 물체를 천천히 쥐어 보고 닿는 순간/강성을 기록 (2026-12-14, 말랑한 물체 잡기 규칙 설계용).

팔 관절은 토크 끔 (손으로 움직여도 됨). 그리퍼만 토크 TQ(기본 30%, 원격조작과 같음)로 켬.
순서: 그리퍼를 열어 둠 -> 카운트다운 동안 물체를 턱 사이에 둠 -> 천천히 닫음 (기본 15도/s)
      -> 멈추는 조건 중 하나: 명령보다 STOP_LAG 넘게 덜 닫힘 / 부하 STOP_LOAD 넘게 0.3초 / 끝까지 닫힘 / 시간 초과
      -> 1초 유지 -> 다시 열고 토크 끔.
기록: data/grip_probe_<label>_<시각>.csv (t, 명령/실제 각도, 부하, 속도)
실행: python calib/grip_probe.py --port COM10 --label soft   (빈손 비교: --label empty)
"""
import os, sys, time, math, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from real.bus import SO101Bus, C2R

ap = argparse.ArgumentParser()
ap.add_argument("--port", default="COM10")
ap.add_argument("--label", default="obj")
ap.add_argument("--rate", type=float, default=15.0, help="닫는 속도 도/s")
ap.add_argument("--tq", type=int, default=300, help="그리퍼 토크 한계 (0.1%%)")
ap.add_argument("--stop-lag", type=float, default=15.0, help="명령보다 이만큼(도) 덜 닫히면 멈춤")
ap.add_argument("--stop-load", type=float, default=260, help="부하가 이보다 0.3초 넘게 크면 멈춤")
ap.add_argument("--stop-rise", type=float, default=25, help="일찍 멈춤: 부하가 자유 닫힘 기준보다 이만큼 오르면 (0이면 끔)")
ap.add_argument("--stop-dlag", type=float, default=1.0, help="일찍 멈춤: 지연이 자유 닫힘 기준보다 이만큼(도) 커지면")
ap.add_argument("--wait", type=float, default=5.0, help="닫기 전 카운트다운 초")
a = ap.parse_args()

HZ = 62.0
G = 5
bus = SO101Bus(a.port)
gid = bus.ids[G]
lo = bus.cal["gripper"]["range_min"] + 40     # 완전히 닫힌 기구 끝 앞까지만 (follower GRIP_GAP)
hi = bus.cal["gripper"]["range_max"] - 40


def deg(raw):
    v = bus.raw_to_q(np.array([0, 0, 0, 0, 0, raw], float))[5]
    return math.degrees(v)


def w1(addr, v):
    for _ in range(5):
        try:
            if bus.pk.write1ByteTxRx(bus.ph, gid, addr, int(v))[0] == 0: return
        except IndexError:
            pass


def w2(addr, v):
    for _ in range(5):
        try:
            if bus.pk.write2ByteTxRx(bus.ph, gid, addr, int(v))[0] == 0: return
        except IndexError:
            pass


def read():
    r = bus.read_raw()
    return r[G], abs(bus.load[G]), bus.vel[G] * C2R


def goto(target, rate_deg, log=None, t0=0.0):
    """그리퍼를 target 카운트까지 천천히."""
    p, _, _ = read()
    cmd = p
    step = math.radians(rate_deg) / C2R / HZ
    while abs(cmd - target) > 0.5:
        cmd = cmd + max(-step, min(step, target - cmd))
        w2(42, cmd)
        time.sleep(1 / HZ)
    time.sleep(0.4)


bus.torque_off_all()
p0, _, _ = read()
if not np.isfinite(p0):
    sys.exit("그리퍼 위치를 못 읽음 - 포트/전원 확인")
print(f"그리퍼 지금 {deg(p0):.0f}도 (열림 {deg(hi):.0f}도 / 닫힘 {deg(lo):.0f}도)")
w2(48, a.tq); w1(41, 30); w2(46, 0); w2(42, p0); w1(40, 1)
print(f"그리퍼만 토크 켬 ({a.tq / 10:.0f}%). 팔은 힘이 빠져 있음 - 손으로 받쳐 주세요")
open_raw = hi if p0 < hi - 100 else p0
goto(open_raw, 40)
for s in range(int(a.wait), 0, -1):
    print(f"  물체를 그리퍼 턱 사이에 두세요 ... {s}")
    time.sleep(1)

os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
path = os.path.join(ROOT, "data", time.strftime(f"grip_probe_{a.label}_%Y%m%d_%H%M%S.csv"))
rows = []
print(f"닫는 중 ({a.rate:.0f}도/s) ...")
p, _, _ = read()
cmd = p
step = math.radians(a.rate) / C2R / HZ
t0 = time.time(); over_t = None; why = "시간 초과"; base = None; n_early = 0
try:
    while time.time() - t0 < 20:
        cmd = max(cmd - step, lo)
        w2(42, cmd)
        p, load, vel = read()
        t = time.time() - t0
        lag = (p - cmd) * C2R   # +면 명령보다 덜 닫힘
        rows.append((t, deg(cmd), deg(p), load, vel, math.degrees(lag)))
        if t > 1.0 and base is None:
            # 자유 닫힘 기준 (0.5~1.0초): 빈손 부하 약 108, 지연 약 2.5도 (grip_probe_empty_20261214_144344)
            seg = [r for r in rows if 0.5 <= r[0] <= 1.0]
            base = (float(np.median([r[3] for r in seg])), float(np.median([r[5] for r in seg])))
            print(f"  자유 닫힘 기준: 부하 {base[0]:.0f}, 지연 {base[1]:.1f}도")
        if base is not None and a.stop_rise > 0:
            early = load > base[0] + a.stop_rise or math.degrees(lag) > base[1] + a.stop_dlag
            n_early = n_early + 1 if early else 0
            if n_early >= 3:
                why = f"닿음 (부하 {load:.0f} = 기준+{load - base[0]:.0f}, 지연 {math.degrees(lag):.1f}도) - 더 안 조임"; break
        if t > 0.3:
            if math.degrees(lag) > a.stop_lag:
                why = f"명령보다 {math.degrees(lag):.1f}도 덜 닫힘"; break
            if load > a.stop_load:
                over_t = over_t or t
                if t - over_t > 0.3:
                    why = f"부하 {load:.0f} 0.3초 넘음"; break
            else:
                over_t = None
            if cmd <= lo and abs(p - cmd) * C2R < math.radians(2):
                why = "끝까지 닫힘 (빈손?)"; break
            # 멈춰서 더 안 닫힘 0.5초 (빈손이면 두 턱이 약 -4도에서 서로 닿음, grip_probe_empty_20261214_144344)
            if len(rows) > 31 and abs(rows[-31][2] - rows[-1][2]) < 0.3:
                why = f"그리퍼가 {deg(p):.1f}도에서 멈춤 (부하 {load:.0f})"; break
        time.sleep(1 / HZ)
    print(f"멈춤: {why}. 지금 자리에서 1초 유지")
    w2(42, p)
    t_end = time.time() + 1.0
    while time.time() < t_end:
        p, load, vel = read()
        rows.append((time.time() - t0, deg(p), deg(p), load, vel, 0.0))
        time.sleep(1 / HZ)
finally:
    goto(open_raw, 40)
    bus.torque_off_all()
    bus.close()
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,cmd_deg,pos_deg,load,vel_rads,lag_deg\n")
        for r in rows:
            f.write(",".join(f"{x:.4f}" for x in r) + "\n")
    print(f"그리퍼 열고 토크 끔. 기록 {path}")

# 요약: 자유 닫힘 부하 기준 -> 처음 부하가 기준+30 넘은 각도(닿음 추정), 그 뒤 부하/각도 기울기
R = np.array(rows)
if len(R) > 40:
    free = R[(R[:, 0] > 0.3) & (R[:, 0] < 0.8), 3]
    base = float(np.median(free)) if len(free) else 0.0
    idx = np.where((R[:, 0] > 0.8) & (R[:, 3] > base + 30))[0]
    print(f"자유 닫힘 부하 기준 {base:.0f}")
    if len(idx):
        i = idx[0]
        print(f"닿음 추정: t {R[i, 0]:.2f}s, 그리퍼 {R[i, 2]:.1f}도, 부하 {R[i, 3]:.0f}, 지연 {R[i, 5]:.1f}도")
        after = R[i:]
        squeeze = R[i, 2] - after[:, 2].min()
        print(f"닿은 뒤 더 닫힌 양 {squeeze:.1f}도, 최대 부하 {after[:, 3].max():.0f}")
        if squeeze > 0.5:
            print(f"  부하 증가 / 각도 = {(after[:, 3].max() - R[i, 3]) / squeeze:.0f} 카운트/도 (작을수록 말랑)")
    else:
        print("부하가 기준보다 뚜렷하게 오른 구간 없음")
