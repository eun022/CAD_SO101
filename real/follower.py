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
# NA 힘 조절 잡기 (2026-12-14, 사용자 선택): 말랑한 물체(속 빈 TPU)는 30%로 닫으면 부하가 빈손과 구분 안 될 만큼 약하게 버팀
#  (grip_probe_soft_20261214_145129: 끝까지 납작) -> 닿음 감지로는 못 멈춤. 대신 그리퍼 힘 한계를 낮게(살살) 두고 닫힘 끝까지 명령
#  = 힘 한계만큼만 쥠. 들어서 NA 무게(run.py가 grip_w로 넣음, 실제 무게 N)가 GRIP_FIRM_W를 GRIP_FIRM_T 넘게 넘으면 꽉 (한 번만, 놓을 때까지 유지)
GRIP_ADAPT = True
TQ_GRIP_SOFT = 150          # 0.1% 단위. 빈손으로 닫히는 데만 부하 약 108 (grip_probe_empty_20261214_144344) -> 남는 쥐는 힘 약 4%
TQ_GRIP_FIRM = 240          # 그리퍼 과부하 보호: 25%(Overload_Torque) 넘게 2초면 20%로 줄임 (읽기 확인 2026-12-14) -> 그 아래로
GRIP_FIRM_W = 0.5           # N (실제 무게 기준, 약 50g) - (2026-12-14 자동화 뒤로는 바닥값만) 잡은 직후 NA 흔들림 3시그마가 더 크면 그 값
GRIP_FIRM_SIGMA = 3.0
GRIP_FIRM_FLOOR = 0.2       # N, 흔들림을 너무 작게 잰 경우 바닥
GRIP_NOISE_T = 0.5          # s, 잡은 뒤(run.py 기준 잡기 0.3초 뒤) 이 시간 동안 grip_w 흔들림을 잼
GRIP_FIRM_T = 0.3           # s
GRIP_STALL_LAG = math.radians(4)   # 살살 모드 '잡음' 판정: 명령보다 이만큼 덜 닫히고 거의 멈춤
GRIP_EMPTY_DEG = 0.0        # 잡음 위치가 이보다 닫혔으면 빈손 (두 턱끼리 약 -4도에서 닿음)
# 2026-12-14 1차 시험 (real_20261214_145737): 15%면 닿는 순간 그리퍼가 느려져 '잡음' 감지는 됨 (말랑 1934),
#  그런데 계속 끝까지 명령해 8도 더 눌러 찌그러짐 -> 잡음 감지 위치에서 GRIP_SOFT_SQUEEZE만 더 조이고 멈춤, 꽉일 때만 GRIP_FIRM_SQUEEZE 더
GRIP_SOFT_SQUEEZE = math.radians(1.0)
GRIP_FIRM_SQUEEZE = math.radians(8.0)
# 같은 시험: NA 무게 출력이 쥐기만 해도(받침대 위) -0.45~-0.7N, 들어도 0.1~0.2N만 더해짐 = 그리퍼 부하를 무게로 읽음 (학습 데이터의 지름길)
#  -> b 누르는 동안 NA 입력의 그리퍼 채널(목표/위치/부하/속도/위치오차)을 b 직전 값으로 고정해 팔 관절만으로 무게를 보게 함
NA_FREEZE_GRIP = True
# 2026-12-14 2차 (real_20261214_150243, 사용자 "조금 찌그러짐"): 자유 닫힘 약 245카운트/s(+-20)에서 물체에 닿아 느려지기 시작(2006)부터
#  '거의 멈춤' 판정(1931)까지 75카운트(6.6도) 눌림 -> 3주기 위치 차분 속도가 자유 닫힘 속도(중앙값)의 GRIP_SLOW_FRAC 밑으로 3주기면 잡음
#  (같은 기록에 적용하면 1978에서 판정, 눌림 약 2.5도). 자유 속도를 못 재면(GRIP_SLOW_MIN 미만, 0.5초 전 닿음) 예전 '거의 멈춤' 판정
GRIP_SLOW_FRAC = 0.78       # (안 씀, 기록용) 2026-12-14 사용자 "값 말고 자동으로" -> 아래 GRIP_SLOW_SIGMA
GRIP_SLOW_SIGMA = 4.0       # 느려짐 = 자유 닫힘 속도 평균 - 4 x 표준편차 밑 (매번 그 잡기에서 잰 값)
GRIP_SLOW_T0 = 0.5          # s, 이때부터 자유 닫힘 속도 수집 (출발 가속 뒤)
GRIP_SLOW_MIN = 100         # 카운트/s
NA_GRIP_IDX = [5, 11, 17, 23, 41]   # na_features 순서: goal pos load vel volt temp dq (각 6) 중 그리퍼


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
        self.grip_w = 0.0            # run.py가 넣는 NA 무게 추정 (실제 무게 N, 잡은 뒤 기준)
        self.g_tq, self.g_firm, self.g_wt = TQ_GRIP, False, None
        self.g_feat0 = None          # b 누른 순간 NA 입력 (그리퍼 채널 고정용)
        # 기록: data/real_<시각>.csv (50Hz, 상태 + 명령/실제 카운트 + 부하)
        os.makedirs(os.path.join(ROOT, "data"), exist_ok=True)
        self.log_path = os.path.join(ROOT, "data", time.strftime("real_%Y%m%d_%H%M%S.csv"))
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._log.write("t,state," + ",".join(f"cmd_{n}" for n in NAMES) + "," + ",".join(f"pos_{n}" for n in NAMES)
                        + "," + ",".join(f"tgt_{n}" for n in NAMES) + ",grip_state,load_grip,grip_contact,"
                        + ",".join(f"load_{n}" for n in NAMES[:5]) + "," + ",".join(f"natau_{n}" for n in NAMES) + ",grip_tq,grip_w\n")
        self._t0 = time.time()

    # ---- 메인 루프에서 부르는 것 ----
    def set_target(self, q, grip_btn=None):
        self.target = np.array(q, float); self.t_target = time.time()
        if grip_btn is not None:
            self.grip_btn = bool(grip_btn)

    def _set_grip_tq(self, v):
        if v == self.g_tq:
            return
        gid = self.bus.ids[5]
        for _ in range(5):
            try:
                if self.bus.pk.write2ByteTxRx(self.bus.ph, gid, 48, int(v))[0] == 0:
                    self.g_tq = v; return
            except IndexError:
                pass

    def _grip_step_adapt(self, r):
        """NA 힘 조절 잡기: 살살(TQ_GRIP_SOFT) 닫힘 끝까지 명령 -> 힘 한계만큼만 쥠, NA 무게가 크면 꽉(TQ_GRIP_FIRM)."""
        if not self.grip_btn:
            if self.gstate != "idle":
                print("[실물 잡기] b 놓음 -> 그리퍼 엶 (시뮬레이션을 다시 따라감)")
                self._set_grip_tq(TQ_GRIP)
            self.gstate = "idle"; return None
        pos = r[5]
        if self.gstate == "idle":
            self.gstate, self.g_cmd, self.g_cnt, self.g_contact = "closing", float(self.cmd_raw[5]), 0, np.nan
            self.g_firm, self.g_wt = False, None
            self.g_feat0 = self.feat.copy() if self.feat is not None else None
            self.g_hist, self.g_vfree, self.g_slow = [], [], 0
            self.g_wn, self.g_wn_t, self.g_wth = [], None, None
            self._set_grip_tq(TQ_GRIP_SOFT)
            self.g_t0 = time.time()
            print(f"[실물 잡기] 살살 닫는 중 (힘 {TQ_GRIP_SOFT / 10:.0f}%) - 들어서 NA 무게가 {GRIP_FIRM_W}N 넘으면 꽉 ({TQ_GRIP_FIRM / 10:.0f}%)")
        if self.gstate == "closing":
            self.g_cmd = max(self.g_cmd - GRIP_CLOSE_RATE / C2R / HZ, self.grip_lo)   # 닫힘 끝 쪽으로 (쥐는 힘 <= 힘 한계)
            lag = (pos - self.g_cmd) * C2R
            vel = abs(self.bus.vel[5]) * C2R
            hit = vel < GRIP_CONTACT_VEL and lag > GRIP_STALL_LAG
            self.g_cnt = self.g_cnt + 1 if (hit and time.time() - self.g_t0 > GRIP_GRACE) else 0
            # 느려짐 판정: 3주기 위치 차분 속도 vs 자유 닫힘 속도
            tn = time.time() - self.g_t0
            self.g_hist.append((tn, pos))
            slow = False
            if len(self.g_hist) > 3:
                (t3, p3) = self.g_hist[-4]
                v3 = (p3 - pos) / max(tn - t3, 1e-3)    # 닫는 방향 +
                vf = float(np.mean(self.g_vfree)) if len(self.g_vfree) >= 10 else 0.0
                vs = max(float(np.std(self.g_vfree)), 5.0) if len(self.g_vfree) >= 10 else 0.0   # 5카운트/s = 위치 양자화 바닥
                v_th = vf - GRIP_SLOW_SIGMA * vs
                if vf >= GRIP_SLOW_MIN:
                    self.g_slow = self.g_slow + 1 if v3 < v_th else 0
                    slow = self.g_slow >= GRIP_CONTACT_N
                if tn > GRIP_SLOW_T0 and not (vf >= GRIP_SLOW_MIN and v3 < v_th):
                    self.g_vfree.append(v3)
            if self.g_cnt >= GRIP_CONTACT_N or slow:
                qd = math.degrees(self.bus.raw_to_q(r)[5])
                self.g_contact = pos
                self.gstate = "empty" if qd < GRIP_EMPTY_DEG else "hold"
                if self.gstate == "hold":   # 그 자리에서 조금만 더 조이고 멈춤 (더 닫지 않음)
                    self.g_hold_t = time.time()
                    self.g_cmd = max(pos - GRIP_SOFT_SQUEEZE / C2R, self.grip_lo)
                print(f"[실물 잡기] {'빈손 (두 턱끼리 닿음)' if self.gstate == 'empty' else '잡음'} (그리퍼 {qd:.0f}도, 부하 {abs(self.bus.load[5]):.0f})")
            elif self.g_cmd <= self.grip_lo and abs(pos - self.g_cmd) * C2R < math.radians(2):
                self.gstate = "empty"; print("[실물 잡기] 끝까지 닫혔는데 닿은 게 없음 (빈손)")
        elif self.gstate == "hold" and not self.g_firm:
            # 잡은 뒤 첫 GRIP_NOISE_T초 grip_w(기준 잡힌 뒤 값)로 흔들림을 재서 문턱 = max(바닥, 3시그마)
            if self.g_wth is None:
                if time.time() - self.g_hold_t > 0.35:   # run.py가 잡은 0.3초 뒤 NA 기준을 잡은 다음부터
                    self.g_wn.append(self.grip_w)
                    self.g_wn_t = self.g_wn_t or time.time()
                    if time.time() - self.g_wn_t > GRIP_NOISE_T:
                        sd = float(np.std(self.g_wn)); mu = float(np.mean(self.g_wn))
                        self.g_wth = max(GRIP_FIRM_FLOOR, mu + GRIP_FIRM_SIGMA * sd)
                        print(f"[실물 잡기] 잡은 뒤 NA 흔들림 {sd:.2f}N -> 꽉 쥐는 문턱 {self.g_wth:.2f}N")
                return self.g_cmd
            if self.grip_w > self.g_wth:
                self.g_wt = self.g_wt or time.time()
                if time.time() - self.g_wt > GRIP_FIRM_T:
                    self.g_firm = True
                    self._set_grip_tq(TQ_GRIP_FIRM)
                    self.g_cmd = max(self.g_contact - GRIP_FIRM_SQUEEZE / C2R, self.grip_lo)
                    print(f"[실물 잡기] NA 무게 {self.grip_w:.2f}N -> 꽉 쥠 (힘 {TQ_GRIP_FIRM / 10:.0f}%)")
            else:
                self.g_wt = None
        return self.g_cmd

    def _grip_step(self, r):
        """b를 누르는 동안 실물 그리퍼 명령 (닫는 방향 = 카운트 감소). 반환: 그리퍼 명령 카운트 또는 None(시뮬 따라감)."""
        if GRIP_ADAPT:
            return self._grip_step_adapt(r)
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
                feat = bus.na_features(self.cmd_raw)
                if NA_FREEZE_GRIP and self.gstate != "idle" and self.g_feat0 is not None:
                    feat[NA_GRIP_IDX] = self.g_feat0[NA_GRIP_IDX]
                self.feat = feat; self.feat_seq += 1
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
                                + ",".join(f"{x:.4f}" for x in self.na_tau) + f",{self.g_tq},{self.grip_w:.3f}\n")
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
