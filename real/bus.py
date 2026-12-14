"""실물 SO-101 (Feetech STS3215) 읽기 + LeRobot 캘리브레이션 -> MuJoCo 관절각(rad) 변환.

관절각 규칙 (Menagerie robotstudio_so101 = TheRobotStudio new_calib 파생):
  팔 관절 4개(pan/lift/elbow/wrist_flex)는 범위 가운데가 0 -> q = (pos - (min+max)/2) * 2pi/4096 * SIGN
  wrist_roll은 config/so101_real.json의 wrist_roll_zero가 0 -> q = wrap(pos - zero) * 2pi/4096 * SIGN
  gripper는 실물 범위 [min, max]를 모델 범위 [-0.1745, 1.7453]에 선형으로 (방향 SIGN)
SIGN은 실물과 화면을 비교해 정함 (real/mirror.py).
"""
import json, math, os, time
import numpy as np
import scservo_sdk as scs

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAL_PATH = os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "lerobot", "calibration",
                        "robots", "so_follower", "so101_follower.json")
if not os.path.exists(CAL_PATH):  # 다른 PC: LeRobot 캘리브레이션이 없으면 저장소 사본 (같은 로봇 기준, 2026-12-14)
    CAL_PATH = os.path.join(ROOT, "config", "so101_follower.json")
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
REAL_CFG = os.path.join(ROOT, "config", "so101_real.json")
_cfg = json.load(open(REAL_CFG, encoding="utf-8")) if os.path.exists(REAL_CFG) else {}
SIGN = {n: float(_cfg.get("sign", {}).get(n, 1)) for n in NAMES}
ROLL_ZERO = float(_cfg.get("wrist_roll_zero", 2047))
GRIP_MODEL = (-0.174533, 1.7453292)
C2R = 2 * math.pi / 4096
ADDR_POS = 56
SAFE_MARGIN = 100  # 카운트 (약 8.8도). 30(2.6도)일 때 팔꿈치가 무게로 3도 넘쳐 경계(+58.9도)를 넘고 버팀 (2026-11-30)


MT_MARGIN = 20   # 멀티턴 모드에서 캘리브레이션 끝 여유 (카운트)


def find_port(default="COM19"):
    """SO-101 모터 보드(CH343, VID:PID 1A86:55D3)의 COM 포트를 찾음. USB를 다시 꽂으면 번호가 바뀜 (COM14 -> COM19 등)."""
    try:
        from serial.tools import list_ports
        for p in list_ports.comports():
            if p.vid == 0x1A86 and p.pid == 0x55D3:
                return p.device
    except Exception:
        pass
    return default


def safe_q_ranges(cal_path=CAL_PATH, multiturn=True):
    """포트를 열지 않고 팔 관절 4개(pan/lift/elbow/wrist_flex)의 실물 안전 구간을 MuJoCo 관절각(rad)으로. (4, 2)
    teleop/run.py --real에서 시뮬 IK 관절 한계를 이 범위로 줄여 시뮬과 실물 자세가 같게 함 (2026-11-30).
    multiturn=True (follower가 멀티턴 모드로 씀): 한 바퀴 경계 문제가 없어 캘리브레이션 범위 그대로."""
    cal = json.load(open(cal_path))
    out = np.zeros((4, 2))
    for k, n in enumerate(NAMES[:4]):
        c = cal[n]; mn, mx, off = c["range_min"], c["range_max"], c["homing_offset"]
        if multiturn:
            lo, hi = mn + MT_MARGIN, mx - MT_MARGIN
        else:
            lo, hi = max(mn, -off + SAFE_MARGIN), min(mx, 4095 - off - SAFE_MARGIN)
        mid = (mn + mx) / 2
        a, b = SIGN[n] * (lo - mid) * C2R, SIGN[n] * (hi - mid) * C2R
        out[k] = (min(a, b), max(a, b))
    return out


class SO101Bus:
    def __init__(self, port="COM19", baud=1000000, cal_path=CAL_PATH):
        self.cal = json.load(open(cal_path))
        self.ids = [self.cal[n]["id"] for n in NAMES]
        self.ph = scs.PortHandler(port or "COM0")
        if port is not None:   # port=None: 변환 함수만 쓰는 오프라인 분석용
            if not self.ph.openPort():
                raise RuntimeError(f"포트 열기 실패: {port}")
            self.ph.setBaudRate(baud)
        self.pk = scs.PacketHandler(0)
        # 안전 구간: 캘리브레이션 범위 안 + (pos + homing_offset)이 0~4095 안 (밖이면 모터가 한 바퀴 착각해 먼 쪽으로 돔)
        self.off = np.array([self.cal[n]["homing_offset"] for n in NAMES], float)
        lo = np.array([self.cal[n]["range_min"] for n in NAMES], float)
        hi = np.array([self.cal[n]["range_max"] for n in NAMES], float)
        # 여유는 한 바퀴 경계 쪽에만 (캘리브레이션 끝은 모터가 스스로 막음)
        self.safe_lo = np.maximum(lo, -self.off + SAFE_MARGIN)
        self.safe_hi = np.minimum(hi, 4095 - self.off - SAFE_MARGIN)
        # 56~63 한 번에: 위치(2) 속도(2) 부하(2) 전압(1) 온도(1)
        self.sync = scs.GroupSyncRead(self.ph, self.pk, ADDR_POS, 8)
        for i in self.ids:
            self.sync.addParam(i)
        self.last = np.full(6, np.nan)
        self.vel = np.zeros(6); self.load = np.zeros(6); self.volt = np.zeros(6); self.temp = np.zeros(6)
        self.multiturn = False
        self.turn = np.zeros(6)   # 논리 위치 = 모터 위치 + turn*4096 (멀티턴에서 켤 때 모터가 세는 바퀴 보정)

    @staticmethod
    def _signed(v, bit):
        return -(v & ((1 << bit) - 1)) if v & (1 << bit) else v

    def enable_multiturn(self):
        """멀티턴 모드 (2026-11-30): 위치 한계 min=max=0 -> 한 바퀴 경계(엔코더 0점)를 넘어도 이어서 셈.
        일반 모드에서는 팔꿈치가 경계(+58.9°)를 넘으면 위치 제어로 못 돌아오고 갇힘 (real_20261130_231326).
        손목 돌리기 시험: 유지 0.0°, 경계를 양방향으로 넘어 따라감 (지연 1~2°).
        위치 한계는 꺼지므로 캘리브레이션 범위(+-MT_MARGIN)로 프로그램에서 자름. 토크는 끈 채로 호출."""
        for i in self.ids:
            for a, v, n in ((40, 0, 1), (55, 0, 1), (9, 0, 2), (11, 0, 2), (55, 1, 1)):
                f = self.pk.write2ByteTxRx if n == 2 else self.pk.write1ByteTxRx
                for _ in range(5):
                    try:
                        if f(self.ph, i, a, v)[0] == scs.COMM_SUCCESS: break
                    except IndexError:
                        pass
        time.sleep(0.05)
        self.multiturn = True
        self.turn[:] = 0
        r = self.read_raw()
        lo = np.array([self.cal[n]["range_min"] for n in NAMES], float)
        hi = np.array([self.cal[n]["range_max"] for n in NAMES], float)
        for k in range(6):   # 캘리브레이션 범위에 가장 가까운 바퀴로 해석
            cands = [r[k] + 4096 * t for t in (-1, 0, 1)]
            dist = [max(lo[k] - c, 0, c - hi[k]) for c in cands]
            self.turn[k] = (-1, 0, 1)[int(np.argmin(dist))]
        self.safe_lo = lo + MT_MARGIN
        self.safe_hi = hi - MT_MARGIN
        return self.read_raw()

    def disable_multiturn(self):
        """원래 위치 한계(캘리브레이션 값)로 되돌림. 토크는 끈 채로 호출."""
        for k, i in enumerate(self.ids):
            n = NAMES[k]
            want = (self.cal[n]["range_min"], self.cal[n]["range_max"])
            for _try in range(5):   # 써 넣고 다시 읽어 확인 (한 번씩 씹힘)
                for a, v, nb in ((40, 0, 1), (55, 0, 1), (9, want[0], 2), (11, want[1], 2), (55, 1, 1)):
                    f = self.pk.write2ByteTxRx if nb == 2 else self.pk.write1ByteTxRx
                    for _ in range(5):
                        try:
                            if f(self.ph, i, a, v)[0] == scs.COMM_SUCCESS: break
                        except IndexError:
                            pass
                    time.sleep(0.005)
                try:
                    got = (self.pk.read2ByteTxRx(self.ph, i, 9)[0], self.pk.read2ByteTxRx(self.ph, i, 11)[0])
                except IndexError:
                    got = None
                if got == want:
                    break
        self.multiturn = False

    def read_raw(self):
        """현재 위치 6개 (모터 카운트). 실패한 값은 직전 값. 속도/부하/전압/온도도 같이 갱신
        (부호: 속도 15번 비트, 부하 10번 비트 = LeRobot/NeuralActuator 학습 데이터와 같은 규칙)."""
        try:
            if self.sync.txRxPacket() == scs.COMM_SUCCESS:
                for k, i in enumerate(self.ids):
                    if self.sync.isAvailable(i, ADDR_POS, 8):
                        pv = self.sync.getData(i, ADDR_POS, 2)
                        self.last[k] = (self._signed(pv, 15) + 4096 * self.turn[k]) if self.multiturn else pv
                        self.vel[k] = self._signed(self.sync.getData(i, 58, 2), 15)
                        self.load[k] = self._signed(self.sync.getData(i, 60, 2), 10)
                        self.volt[k] = self.sync.getData(i, 62, 1)
                        self.temp[k] = self.sync.getData(i, 63, 1)
        except IndexError:   # SDK가 잘린 패킷에서 가끔 던짐
            pass
        return self.last.copy()

    def na_features(self, goal_raw):
        """NeuralActuator 42차원 입력 (na/telemetry.py와 같은 순서·단위):
        goal(rad) pos(rad) load(카운트) vel(스텝/s) volts(0.1V) temp(도) goal-pos(rad)"""
        g = self.raw_to_q(goal_raw); p = self.raw_to_q(self.last)
        dq = g - p
        dq[4] = (dq[4] + math.pi) % (2 * math.pi) - math.pi   # 손목 돌리기 한 바퀴 넘김
        return np.concatenate([g, p, self.load, self.vel, self.volt, self.temp, dq]).astype(np.float32)

    def write_goal_raw(self, raw):
        """목표 위치 6개를 한 번에 (Goal_Position, sync write)."""
        gw = scs.GroupSyncWrite(self.ph, self.pk, 42, 2)
        for k, i in enumerate(self.ids):
            v = int(round(raw[k]))
            if self.multiturn:   # 논리 -> 모터 위치, 음수는 15번 비트 부호
                v -= int(4096 * self.turn[k])
                v = (0x8000 | min(-v, 0x7FFF)) if v < 0 else min(v, 0x7FFF)
            gw.addParam(i, [v & 0xFF, (v >> 8) & 0xFF])
        try:
            gw.txPacket()
        except IndexError:
            pass

    def write_each(self, addr, vals, nbytes):
        for k, i in enumerate(self.ids):
            f = self.pk.write2ByteTxRx if nbytes == 2 else self.pk.write1ByteTxRx
            for _ in range(5):
                try:
                    if f(self.ph, i, addr, int(vals[k]))[0] == scs.COMM_SUCCESS:
                        break
                except IndexError:
                    pass
            else:
                raise RuntimeError(f"쓰기 실패 id {i} addr {addr}")

    def q_to_raw(self, q):
        """MuJoCo 관절각(rad) -> 모터 카운트 (raw_to_q의 역)."""
        raw = np.zeros(6)
        for k, n in enumerate(NAMES):
            c = self.cal[n]; mn, mx = c["range_min"], c["range_max"]
            if n == "gripper":
                f = (q[k] - GRIP_MODEL[0]) / (GRIP_MODEL[1] - GRIP_MODEL[0])
                if SIGN[n] < 0: f = 1 - f
                raw[k] = mn + f * (mx - mn)
            elif n == "wrist_roll":
                raw[k] = (ROLL_ZERO + SIGN[n] * q[k] / C2R) % 4096
            else:
                raw[k] = (mn + mx) / 2 + SIGN[n] * q[k] / C2R
        return raw

    def raw_to_q(self, raw):
        q = np.zeros(6)
        for k, n in enumerate(NAMES):
            c = self.cal[n]; mn, mx = c["range_min"], c["range_max"]
            if n == "gripper":
                f = (raw[k] - mn) / max(mx - mn, 1)
                if SIGN[n] < 0: f = 1 - f
                q[k] = GRIP_MODEL[0] + f * (GRIP_MODEL[1] - GRIP_MODEL[0])
            elif n == "wrist_roll":
                dc = (raw[k] - ROLL_ZERO + 2048) % 4096 - 2048   # 한 바퀴 넘김 처리
                q[k] = SIGN[n] * dc * C2R
            else:
                q[k] = SIGN[n] * (raw[k] - (mn + mx) / 2) * C2R
        return q

    def unsafe(self, raw):
        """안전 구간 밖인 관절: [(이름, 지금 각도, 안전 구간 끝 각도)] (각도는 MuJoCo 기준 도)"""
        out = []
        for k, n in enumerate(NAMES):
            if raw[k] < self.safe_lo[k] or raw[k] > self.safe_hi[k]:
                edge = self.safe_lo[k] if raw[k] < self.safe_lo[k] else self.safe_hi[k]
                r2 = raw.copy(); r2[k] = edge
                out.append((n, math.degrees(self.raw_to_q(raw)[k]), math.degrees(self.raw_to_q(r2)[k])))
        return out

    def clamp_safe(self, raw):
        return np.clip(raw, self.safe_lo, self.safe_hi)

    def read_q(self):
        return self.raw_to_q(self.read_raw())

    def torque_off_all(self):
        for i in self.ids:
            self.pk.write1ByteTxRx(self.ph, i, 40, 0)

    def close(self):
        self.ph.closePort()
