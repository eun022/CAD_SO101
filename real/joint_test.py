"""실물 SO-101 첫 동작 시험: 팔이 안전 구간(real/bus.py)에 들어오면 모든 관절을 토크로 잡고, 관절 하나씩 +-5도를 천천히 갔다 옴.
끝나면 접힌 자세 근처(안전 구간 안)로 천천히 옮기고 토크 끔.
안전: 토크 한계 30%, 약 9 deg/s, 명령과 실제 차이 5도가 0.5초 지속되면 전체 토크 끄고 중단,
안전 구간 안쪽만, 끝나면 토크 끔. 실행: python real/joint_test.py [--deg 5]"""
import os, sys, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import scservo_sdk as scs
from real.bus import SO101Bus, NAMES

ap = argparse.ArgumentParser(); ap.add_argument("--deg", type=float, default=5.0)
ap.add_argument("--port", default="COM19"); a = ap.parse_args()
TQ_LIM, STEP, LAG, LAG_T = 300, 2, 57, 0.5
D = int(round(a.deg * 4096 / 360))

bus = SO101Bus(a.port); pk, ph = bus.pk, bus.ph


def w2(i, addr, v):
    for _ in range(5):
        if pk.write2ByteTxRx(ph, i, addr, int(v))[0] == scs.COMM_SUCCESS: return
    raise RuntimeError(f"쓰기 실패 id {i} addr {addr}")


def w1(i, addr, v):
    for _ in range(5):
        if pk.write1ByteTxRx(ph, i, addr, int(v))[0] == scs.COMM_SUCCESS: return
    raise RuntimeError(f"쓰기 실패 id {i} addr {addr}")


def read():
    for _ in range(5):
        r = bus.read_raw()
        if np.all(np.isfinite(r)): return r
    raise RuntimeError("읽기 실패")


class Abort(Exception): pass


def move(k, i, frm, to, hold):
    """관절 k를 frm -> to로 STEP씩. 다른 관절은 hold에 그대로. 최대 추종 오차 반환."""
    g = frm; worst = 0; lag_since = None; t_arrive = None
    while True:
        if g != to:
            g = g + np.sign(to - g) * min(STEP, abs(to - g)); w2(i, 42, g)
        r = read()
        e = abs(r[k] - g); worst = max(worst, e)
        if e > LAG:
            lag_since = lag_since or time.time()
            if time.time() - lag_since > LAG_T:
                raise Abort(f"{NAMES[k]}: 명령 {g} 실제 {r[k]:.0f} (차이 {e * 360 / 4096:.1f}도) 0.5초 넘게 못 따라감")
        else:
            lag_since = None
        drift = np.abs(np.delete(r - hold, k)).max()
        if drift > LAG:
            raise Abort(f"다른 관절이 {drift * 360 / 4096:.1f}도 밀림")
        if g == to:
            t_arrive = t_arrive or time.time()
            if e < 8 or time.time() - t_arrive > 1.0:   # 중력 때문에 몇 도 남아도 1초 뒤 끝
                return worst, r[k]
        time.sleep(0.02)


def move_multi(goal, hold):
    """여러 관절을 동시에 goal로 STEP씩 (안전 구간으로 자름)."""
    goal = bus.clamp_safe(np.asarray(goal, float)); g = hold.astype(float).copy(); lag_since = None; t_arrive = None
    while True:
        d = goal - g; g = g + np.clip(d, -STEP, STEP)
        for k in range(6):
            if d[k] != 0: w2(bus.ids[k], 42, int(round(g[k])))
        r = read(); e = np.abs(r - g)
        if e.max() > LAG:
            lag_since = lag_since or time.time()
            if time.time() - lag_since > LAG_T:
                raise Abort(f"{NAMES[int(e.argmax())]} 못 따라감 ({e.max() * 360 / 4096:.1f}도)")
        else:
            lag_since = None
        if np.all(g == goal):
            t_arrive = t_arrive or time.time()
            if e.max() < 10 or time.time() - t_arrive > 1.0:
                return r
        time.sleep(0.02)


try:
    print("팔을 안전 구간 자세로 (어깨 세우고 팔꿈치 ㄱ자) 잡아 주세요. 2초 동안 안전 구간이면 토크를 켭니다 (최대 90초 대기)", flush=True)
    t_wait = time.time(); ok_since = None; t_print = 0
    while True:
        r0 = read(); bad = bus.unsafe(r0)
        if not bad:
            ok_since = ok_since or time.time()
            if time.time() - ok_since > 2.0: break
        else:
            ok_since = None
            if time.time() - t_print > 2:
                t_print = time.time()
                print("  안전 구간 밖: " + ", ".join(f"{n} {q:+.0f}도 (-> {e:+.0f}도까지)" for n, q, e in bad), flush=True)
        if time.time() - t_wait > 90:
            raise Abort("90초 안에 안전 구간 자세가 안 됨 - 토크 안 켬")
        time.sleep(0.05)
    print("시작 자세 (카운트):", r0.astype(int).tolist(), flush=True)
    for k, n in enumerate(NAMES):
        i = bus.ids[k]
        w2(i, 48, TQ_LIM); w1(i, 41, 20); w2(i, 46, 0); w2(i, 42, int(r0[k]))
    for k, n in enumerate(NAMES):
        w1(bus.ids[k], 40, 1)
    print("모든 관절 토크 켬 (지금 자세 유지, 힘 30%). 3초 뒤 시작 - 손 떼 주세요", flush=True)
    time.sleep(3.0)
    hold = read()
    print("유지 3초 뒤 밀림(도):", np.round((hold - r0) * 360 / 4096, 1).tolist(), flush=True)
    for k, n in enumerate(NAMES):
        i = bus.ids[k]; c = bus.cal[n]; start = int(hold[k])
        lo_ok = start - D >= bus.safe_lo[k]
        hi_ok = start + D <= bus.safe_hi[k]
        res = []
        for sgn, ok in ((+1, hi_ok), (-1, lo_ok)):
            if not ok:
                res.append(f"{'+' if sgn > 0 else '-'}{a.deg:.0f}도 건너뜀(한계 근처)"); continue
            q_before = bus.raw_to_q(read())[k]
            worst1, reached = move(k, i, start, start + sgn * D, hold)
            q_after = bus.raw_to_q(read())[k]
            worst2, back = move(k, i, start + sgn * D, start, hold)
            res.append(f"{'+' if sgn > 0 else '-'}{a.deg:.0f}도: 도달 {(reached - start) * 360 / 4096:+.1f}도 "
                       f"(MuJoCo각 {np.degrees(q_after - q_before):+.1f}), 최대 지연 {max(worst1, worst2) * 360 / 4096:.1f}도, "
                       f"복귀 오차 {(back - start) * 360 / 4096:+.1f}도")
        print(f"[{n}] " + " | ".join(res), flush=True)
        hold = read()
    print("시험 끝 - 접힌 자세 근처로 천천히 옮김 (팔꿈치 먼저, 그다음 어깨)", flush=True)
    park = hold.copy(); park[2] = bus.safe_hi[2] - 20
    hold = move_multi(park, hold)
    park = hold.copy(); park[1] = bus.safe_lo[1] + 20
    hold = move_multi(park, hold)
    print("주차 완료, 토크 끔 (남은 몇 도는 처질 수 있음)", flush=True)
except Abort as e:
    print("중단:", e, flush=True)
except Exception as e:
    print("오류:", repr(e), flush=True)
finally:
    bus.torque_off_all(); time.sleep(0.05); bus.torque_off_all()
    bus.close()
    print("모든 관절 토크 끔", flush=True)
