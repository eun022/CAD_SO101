"""실물 SO-101이 MuJoCo 로봇의 관절 명령을 따라가게 하는 스레드 (teleop/run.py --real).

시작: 팔이 안전 구간(real/bus.py)에 들어올 때까지 기다림 (접힌 쉬는 자세는 밖 -> 손으로 어깨 세우고 팔꿈치 ㄱ자)
      -> 지금 자세에서 토크 켬 -> 처음엔 느리게(START_RATE) 시뮬레이션 자세로 다가감 -> 이후 RATE로 따라감
안전: 명령은 안전 구간으로 자름, 관절 속도 제한, 토크 한계 TQ_ARM/TQ_GRIP,
      명령과 실제가 LAG_STOP 넘게 LAG_T초 벌어지면 그 자리에서 멈춤(따라가기 중지, 토크는 유지),
      목표가 STALE초 넘게 안 오면 그 자리 유지, 끝낼 때 접힌 쪽으로 천천히 옮긴 뒤 토크 끔.
"""
import os, sys, time, threading, math
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
from real.bus import SO101Bus, NAMES, C2R, _cfg
PARK_RAW = _cfg.get("park_raw")   # 사용자가 접어 둔 주차 자세 (카운트 6), 없으면 예전 방식(안전 구간 끝)
MULTITURN = True   # 2026-11-30: 팔꿈치 경계 갇힘 해결 (real/bus.py enable_multiturn)

HZ = 1 / 0.01605      # NeuralActuator 학습 데이터 주기 (약 62Hz)에 맞춤
RATE = 1.0            # rad/s, 관절당 (1.5에서 어깨/팔꿈치가 20도 넘게 뒤처져 멈춤, 2026-11-30)
START_RATE = 0.4      # rad/s, 시작할 때 시뮬레이션 자세로 다가가는 속도
TQ_ARM, TQ_GRIP = 1000, 300  # 0.1% 단위 (팔 50%는 자기 무게를 못 들어 뒤처짐 -> 100%, 2026-11-30)
LEASH = math.radians(20)      # 명령은 실제 위치에서 이만큼 앞까지만 (손으로 막아도 멈추지 않고, 놓아도 크게 안 튐)
LAG_STOP = math.radians(40)   # 비상용 멈춤 (2026-11-30: 20도/0.5초는 손으로 막아 힘을 느끼면 바로 걸려 끊김)
LAG_T = 1.0
STALE = 0.3
GRIP_GAP = 40         # 카운트 (약 3.5도): 실물 그리퍼를 완전히 닫힌 기구 끝까지 누르지 않음
# 실물 잡기 (2026-11-30, 1단계): b를 누르는 동안 실물 그리퍼는 시뮬레이션을 따르지 않고 스스로 닫다가 닿으면 조금만 더 조임
GRIP_CLOSE_RATE = 0.6       # rad/s 닫는 속도
GRIP_CONTACT_LAG = math.radians(2.5) # 명령보다 이만큼 덜 닫혔거나
GRIP_CONTACT_VEL = 0.15     # (실제 그리퍼가 거의 멈춤 rad/s 미만일 때만) - 움직이는 중 뒤처짐과 구분
GRIP_CONTACT_LOAD = 140     # 부하(0.1% 단위)가 이보다 크면 닿음. real_20261130_230006: 물체를 잡고 3.4° 덜 닫힘, 부하 164~172인데
                            #  예전 기준(4°, 260)에 못 미쳐 끝까지 닫기 유지됨 -> 낮춤
GRIP_CONTACT_N = 3          # 연속 몇 주기 (약 50ms)
GRIP_GRACE = 0.3            # 닫기 시작 후 이 시간은 판정 안 함 (출발 지연 4.5°를 닿음으로 오판, real_20261130_223655)
GRIP_SQUEEZE = math.radians(2.5)     # 닿은 위치에서 더 조이는 양 (이 차이만큼만 모터가 밈)


class RealFollower:
    def __init__(self, port="COM19"):
        self.bus = SO101Bus(port)
        self.target = None          # MuJoCo 관절각 (rad, 6)
        self.t_target = 0.0
        self.q_real = np.full(6, np.nan)
        self.qd_real = np.zeros(6)
        self.state = "init"         # init -> wait_safe -> approach -> follow / frozen -> parked
        self.msg = ""
        self.max_err = 0.0
        self._stop = threading.Event()
        self._th = None
        self.grip_lo = self.bus.cal["gripper"]["range_min"] + GRIP_GAP
        self.feat, self.feat_seq = None, 0    # NeuralActuator 입력 (매 주기 갱신)
        self.grip_btn = False
        self.na_tau = np.full(6, np.nan)   # run.py가 NA 응답마다 채움 (기록용)
        self.gstate, self.g_cmd, self.g_cnt, self.g_contact = "idle", None, 0, np.nan
        # 기록: data/real_<시각>.csv (50Hz, 상태 + 명령/실제 카운트 + 부하)
        os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
        self.log_path = os.path.join(ROOT, "data", time.strftime("real_%Y%m%d_%H%M%S.csv"))
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._log.write("t,state," + ",".join(f"cmd_{n}" for n in NAMES) + "," + ",".join(f"pos_{n}" for n in NAMES)
                        + "," + ",".join(f"tgt_{n}" for n in NAMES) + ",grip_state,load_grip,grip_contact,"
                        + ",".join(f"load_{n}" for n in NAMES[:5]) + "," + ",".join(f"natau_{n}" for n in NAMES) + "\n")
        self._t0 = time.time()

    # ---- 메인 루프에서 부르는 것 ----
    def set_target(self, q, grip_btn=None):
        self.target = np.array(q, float); self.t_target = time.time()
        if grip_btn is not None:
            self.grip_btn = bool(grip_btn)

    def _grip_step(self, r):
        """b를 누르는 동안 실물 그리퍼 명령 (닫는 방향 = 카운트 감소). 반환: 그리퍼 명령 카운트 또는 None(시뮬 따라감)."""
        if not self.grip_btn:
            if self.gstate != "idle":
                print("[실물 잡기] b 놓음 -> 그리퍼 엶 (시뮬레이션을 다시 따라감)")
            self.gstate = "idle"; return None
        pos, load = r[5], abs(self.bus.load[5])
        if self.gstate == "idle":
            self.gstate, self.g_cmd, self.g_cnt, self.g_contact = "closing", float(self.cmd_raw[5]), 0, np.nan
            self.g_t0 = time.time()
            print("[실물 잡기] 닫는 중 - 닿으면 조금만 더 조이고 멈춤")
        if self.gstate == "closing":
            self.g_cmd = max(self.g_cmd - GRIP_CLOSE_RATE / C2R / HZ, self.grip_lo)
            lag = (pos - self.g_cmd) * C2R   # +면 명령보다 덜 닫힘 (막힘)
            vel = abs(self.bus.vel[5]) * C2R
            hit = vel < GRIP_CONTACT_VEL and (lag > GRIP_CONTACT_LAG or load > GRIP_CONTACT_LOAD)
            self.g_cnt = self.g_cnt + 1 if (hit and time.time() - self.g_t0 > GRIP_GRACE) else 0
            if self.g_cnt >= GRIP_CONTACT_N:
                self.g_contact = pos
                self.g_cmd = max(pos - GRIP_SQUEEZE / C2R, self.grip_lo)
                self.gstate = "hold"
                print(f"[실물 잡기] 닿음 (그리퍼 {math.degrees(self.bus.raw_to_q(r)[5]):.0f}도, 부하 {load:.0f}, 지연 {math.degrees(lag):.1f}도)"
                      f" -> {math.degrees(GRIP_SQUEEZE):.1f}도만 더 조이고 유지")
            elif self.g_cmd <= self.grip_lo and abs(pos - self.g_cmd) * C2R < math.radians(2):
                self.gstate = "empty"
                print("[실물 잡기] 끝까지 닫혔는데 닿은 게 없음 (빈손)")
        return self.g_cmd

    def start(self, wait_s=120):
        """팔을 안전 구간에 놓을 때까지 기다린 뒤 토크 켜고 스레드 시작 (블로킹). 실패하면 False."""
        bus = self.bus
        bus.torque_off_all()
        if MULTITURN:
            # 멀티턴 모드: 한 바퀴 경계가 없어 쉬는 자세(접힌 자세)에서 바로 시작 가능 -> 손으로 들 필요 없음
            r = bus.enable_multiturn()
            if not np.all(np.isfinite(r)):
                print("[실물] 위치 읽기 실패 - 실물 연결 없이 시뮬레이션만 진행합니다"); self.state = "off"; return False
            print(f"[실물] 멀티턴 모드 켬 (바퀴 보정 {bus.turn.astype(int).tolist()}) - 지금 자세에서 토크를 켭니다")
            return self._torque_on(r)
        print("[실물] 팔을 손으로 들어 어깨는 세우고 팔꿈치는 ㄱ자로 잡아 주세요. 2초 동안 안전 구간이면 토크를 켭니다.")
        t0, ok_since, t_print = time.time(), None, 0
        while True:
            r = bus.read_raw()
            if not np.all(np.isfinite(r)):
                time.sleep(0.05); continue
            bad = [x for x in bus.unsafe(r) if x[0] in NAMES[:4]]   # 그리퍼/손목 돌리기는 시작 판정에서 뺌 (닫힌 그리퍼 -11°로 막힘)
            if not bad:
                ok_since = ok_since or time.time()
                if time.time() - ok_since > 2.0:
                    break
            else:
                ok_since = None
                if time.time() - t_print > 1.5:
                    t_print = time.time()
                    print("[실물]   안전 구간 밖: " + ", ".join(f"{n} {q:+.0f}도 (-> {e:+.0f}도까지)" for n, q, e in bad))
            if time.time() - t0 > wait_s:
                print("[실물] 시간 초과 - 실물 연결 없이 시뮬레이션만 진행합니다")
                self.state = "off"; return False
            time.sleep(0.05)
        return self._torque_on(r)

    def _torque_on(self, r):
        bus = self.bus
        tq = [TQ_ARM] * 5 + [TQ_GRIP]
        bus.write_each(48, tq, 2)       # 토크 한계
        bus.write_each(41, [30] * 6, 1)  # 가속
        bus.write_each(46, [0] * 6, 2)   # 속도 (0 = 최대, 속도 제한은 여기서)
        bus.write_goal_raw(r)
        bus.write_each(40, [1] * 6, 1)
        self.cmd_raw = r.astype(float)
        self.q_real = bus.raw_to_q(r)
        self.state = "approach"
        print("[실물] 토크 켬 - 손을 떼 주세요. 시뮬레이션 자세로 천천히 다가갑니다")
        self._th = threading.Thread(target=self._run, daemon=True); self._th.start()
        return True

    def stop(self, park=True):
        self._stop.set()
        if self._th:
            self._th.join(timeout=2)
        if self.state in ("off", "init"):
            try: self.bus.close()
            except Exception: pass
            return
        try:
            if park:
                print("[실물] 접힌 쪽으로 천천히 옮긴 뒤 토크를 끕니다 (팔 근처에 손을 두세요)")
                self._park()
        except Exception as e:
            print("[실물] 주차 중 오류:", repr(e))
        finally:
            for _ in range(2):
                try: self.bus.torque_off_all()
                except Exception: pass
            if self.bus.multiturn:
                try:
                    self.bus.disable_multiturn(); print("[실물] 위치 한계를 원래(캘리브레이션) 값으로 되돌림")
                except Exception as e:
                    print("[실물] 위치 한계 되돌리기 실패:", repr(e))
            self.bus.close()
            self.state = "parked"
            try: self._log.close()
            except Exception: pass
            print(f"[실물] 토크 끔. 기록 {self.log_path}")

    # ---- 스레드 ----
    def _run(self):
        bus = self.bus; dt = 1.0 / HZ; lag_since = None; t_next = time.time()
        while not self._stop.is_set():
            r = bus.read_raw()
            if np.all(np.isfinite(r)):
                self.q_real = bus.raw_to_q(r)
                self.qd_real = bus.vel * C2R   # rad/s (부호 = 관절각과 같음, SIGN 모두 +1)
                self.feat = bus.na_features(self.cmd_raw); self.feat_seq += 1
            if self.state in ("approach", "follow"):
                fresh = self.target is not None and time.time() - self.t_target < STALE
                goal = bus.clamp_safe(bus.q_to_raw(self.target)) if fresh else self.cmd_raw
                if fresh:
                    # 손목 돌리기: 한 바퀴 넘김 -> 지금 명령에서 가까운 쪽으로
                    goal[4] = self.cmd_raw[4] + ((goal[4] - self.cmd_raw[4] + 2048) % 4096 - 2048)
                    goal = bus.clamp_safe(goal)
                # 그리퍼: 기구 멈춤(완전히 닫힘)까지 누르면 과부하 보호로 힘이 꺼짐 -> 닫힘 끝에서 GRIP_GAP 앞까지만
                goal[5] = max(goal[5], self.grip_lo)
                rate = START_RATE if self.state == "approach" else RATE
                dmax = rate / C2R / HZ
                self.cmd_raw = bus.clamp_safe(self.cmd_raw + np.clip(goal - self.cmd_raw, -dmax, dmax))
                if np.all(np.isfinite(r)):   # 목줄: 팔 관절 명령은 실제 위치 +-LEASH 안 (그리퍼는 잡을 때 막히는 게 정상이라 제외)
                    lim = LEASH / C2R
                    self.cmd_raw[:5] = np.clip(self.cmd_raw[:5], r[:5] - lim, r[:5] + lim)
                    if self.state == "follow":
                        gc = self._grip_step(r)
                        if gc is not None:
                            self.cmd_raw[5] = gc
                bus.write_goal_raw(self.cmd_raw)
                if self.state == "approach" and fresh and np.abs(goal - self.cmd_raw).max() * C2R < math.radians(2):
                    self.state = "follow"; print("[실물] 시뮬레이션 자세에 도착 - 이제 따라갑니다")
                err = np.abs(r - self.cmd_raw) * C2R if np.all(np.isfinite(r)) else np.zeros(6)
                err[5] = 0.0   # 그리퍼는 물체를 잡으면 원래 명령만큼 못 닫힘 -> 멈춤 판정에서 뺌 (2026-11-30)
                self.max_err = max(self.max_err * 0.999, float(err.max()))
                if err.max() > LAG_STOP:
                    lag_since = lag_since or time.time()
                    if time.time() - lag_since > LAG_T:
                        k = int(err.argmax())
                        self.cmd_raw = r.astype(float); bus.write_goal_raw(self.cmd_raw)
                        self.state = "frozen"
                        self.msg = f"{NAMES[k]} 명령과 {math.degrees(err[k]):.0f}도 차이 {LAG_T}초 -> 그 자리에서 멈춤"
                        print("[실물] " + self.msg + " (따라가기 중지, 토크는 유지. 창을 닫으면 주차 후 토크 끔)")
                else:
                    lag_since = None
            try:
                tgt = bus.q_to_raw(self.target) if self.target is not None else np.full(6, np.nan)
                self._log.write(f"{time.time() - self._t0:.3f},{self.state}," + ",".join(f"{x:.0f}" for x in self.cmd_raw)
                                + "," + ",".join(f"{x:.0f}" for x in r) + "," + ",".join(f"{x:.0f}" for x in tgt)
                                + f",{self.gstate},{bus.load[5]:.0f},{self.g_contact:.0f},"
                                + ",".join(f"{x:.0f}" for x in bus.load[:5]) + ","
                                + ",".join(f"{x:.4f}" for x in self.na_tau) + "\n")
            except Exception:
                pass
            t_next += dt
            time.sleep(max(0.0, t_next - time.time()))

    def _move(self, goal, joints, t_max=None):
        """지정 관절만 goal로 천천히 (안전 구간 무시 - 주차 전용).
        제한 시간은 거리에 맞춤 (2026-12-02: 고정 6초 = 0.4 rad/s로 137°까지라, 팔꿈치 187°·손목 166°가 덜 접힘)."""
        bus = self.bus; dmax = START_RATE / C2R / HZ; t0 = time.time()
        if t_max is None:
            dist = float(np.abs((goal - self.cmd_raw)[joints]).max()) * C2R   # rad
            t_max = dist / START_RATE * 1.3 + 2.0
        while time.time() - t0 < t_max:
            d = np.zeros(6); d[joints] = (goal - self.cmd_raw)[joints]
            if np.abs(d).max() < 1: break
            self.cmd_raw = self.cmd_raw + np.clip(d, -dmax, dmax)
            bus.write_goal_raw(self.cmd_raw); time.sleep(1.0 / HZ)
        time.sleep(0.4)

    def _park(self):
        bus = self.bus
        r = bus.read_raw(); self.cmd_raw = r.astype(float)
        if PARK_RAW is not None:
            # 사용자가 접어 둔 자세 (config/so101_real.json park_raw, 2026-11-30)
            park = np.array(PARK_RAW, float)
            park[4] = self.cmd_raw[4] + ((park[4] - self.cmd_raw[4] + 2048) % 4096 - 2048)   # 손목 돌리기 가까운 쪽
            # 1) 몸통·손목 돌리기·그리퍼 -> 주차 값, 손목 꺾기 -> 주차 값 (캘리브레이션 끝 너머는 모터가 끝에서 멈춤)
            self._move(park, [0, 3, 4, 5])
            # 2) 팔꿈치 접기 -> 3) 어깨 내리기. 주차 자세는 한 바퀴 경계 너머(접힌 끝)라 힘을 낮추고 감
            #    (경계를 넘으면 모터가 접히는 쪽으로 미는데, 그게 주차 방향과 같아 기구 끝에 부드럽게 닿음)
            for k in (2, 1):
                bus.pk.write2ByteTxRx(bus.ph, bus.ids[k], 48, 400)
                self._move(park, [k])
            time.sleep(0.5)
            return
        for k, edge in ((2, bus.safe_hi[2] - 20), (1, bus.safe_lo[1] + 20)):   # 팔꿈치 접기 -> 어깨 내리기
            goal = self.cmd_raw.copy(); goal[k] = edge
            dmax = START_RATE / C2R / HZ
            t0 = time.time()
            while np.abs(goal - self.cmd_raw).max() > 1 and time.time() - t0 < 8:
                self.cmd_raw = bus.clamp_safe(self.cmd_raw + np.clip(goal - self.cmd_raw, -dmax, dmax))
                bus.write_goal_raw(self.cmd_raw); time.sleep(1.0 / HZ)
            time.sleep(0.5)
