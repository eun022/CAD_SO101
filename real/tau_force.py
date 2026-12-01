"""NeuralActuator 관절 토크(tau)로 그리퍼 끝 외력 추정 (2026-11-30, 실물 연동용).

NA force_pred는 매달린 무게(z)로만 학습돼 손으로 막는 힘에 반응하지 않음 (real_20261130_220826/221156).
NA tau = 서보 신호로 추정한 모터 토크. 거의 정지 상태에서 모터 토크 + 외부 토크 = 중력 토크 이므로
  tau_ext = g(q) - tau_NA        (g = MuJoCo qfrc_bias, 실물 관절각 q에서, 속도 0)
  F = (J^T)^+ tau_ext            (J = 그리퍼 끝(고정 턱 끝 site) 위치 자코비안, 팔 관절 4개, 감쇠 최소제곱)

헛힘 보정 (2026-11-30): 닿은 게 없어도 자세에 따라 끝 힘 약 1.5N (카메라 등 모델에 없는 무게, NA-실물 차이).
  보정 모드(--na-calib)에서 자유 운동 중 tau_ext를 모아 관절별로 tau_ext ≈ a*g + b + c*vel 맞춤 -> config/na_tau_bias.json
  평소에는 이 값을 빼고, 남은 치우침은 기준 잡기(2초 평균, 버튼 a)로 뺌. 힘 = 로봇이 받는 외력 (로봇 베이스 좌표).
"""
import json, os
import numpy as np
import mujoco

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIAS_PATH = os.path.join(ROOT, "config", "na_tau_bias.json")   # (자세 보정, 사용자 "더 별로" -> 지금은 .disabled)
FRIC_PATH = os.path.join(ROOT, "config", "na_tau_fric.json")   # 움직일 때 저항(마찰) 보정 (2026-11-30)
V0 = 0.05          # rad/s, 쿨롱 마찰을 tanh(v/V0)로 부드럽게
# 끝 기준 움직임 저항 제거 (2026-11-30, real_20261130_224029 자유 운동 분석: 움직임 반대 방향 힘
#  2cm/s 미만 0.07N, 5~10cm/s 0.47N, 10~20cm/s 0.96N, 20cm/s 이상 1.12N ≈ 6.5 N·s/m, 1N 남짓에서 포화).
#  관절별 전부 빼기(c, d)는 상관 약한 어깨/팔꿈치 잡음 + 30~50ms 지연으로 '혼자 움직임' -> 끔.
#  여기서는 끝 속도 방향 성분만, 측정된 저항(반대 방향 성분)보다 많이는 절대 안 뺌 -> 움직이는 방향으로 미는 힘은 생기지 않음
DRAG_B = 6.5       # N·s/m
DRAG_MAX = 1.0     # N
DRAG_GAIN = 0.7    # 빼는 비율
DRAG_VEL_HZ = 8.0  # 끝 속도 저역통과
LAMBDA = 0.02      # 감쇠 최소제곱 (특이 자세에서 힘이 튀지 않게)
BASE_S = 2.0


class TauForce:
    def __init__(self, m, site_id, recording=False):
        self.m, self.site = m, site_id
        self.d = mujoco.MjData(m)
        self.jp = np.zeros((3, m.nv))
        self.base, self.b_sum, self.b_n, self.t0 = None, np.zeros(4), 0, None
        self.tau_ext = np.zeros(4)
        self.recording = recording
        self.samples = []   # (g4, vel4, tau_ext4)
        self.coef = None    # (4, 3): a, b, c
        if not recording and os.path.exists(BIAS_PATH):
            cfg = json.load(open(BIAS_PATH, encoding="utf-8"))
            self.coef = np.array(cfg["coef"], float)
            print(f"NA tau 헛힘 보정 사용 ({BIAS_PATH}, {cfg.get('n')}개 샘플로 맞춤, {cfg.get('date')})")
        self.p_prev, self.t_prev, self.v_tip = None, 0.0, np.zeros(3)
        self.f_drag_comp = np.zeros(3)
        self.last_F = None
        self.drag = False   # 끝 기준 저항 제거: 사용자 "이상한 보정 다 없애" (2026-11-30) -> 끔
        self.fric = None    # (4, 2): 점성 c, 쿨롱 d  -> tau_ext에서 c*v + d*tanh(v/V0)를 뺌
        if not recording and os.path.exists(FRIC_PATH):
            cfg = json.load(open(FRIC_PATH, encoding="utf-8"))
            self.fric = np.array(cfg["fric"], float)
            print(f"NA tau 움직임 저항 보정 사용 ({FRIC_PATH}, {cfg.get('n')}개 샘플, {cfg.get('date')})")

    def rezero(self, t):
        self.base, self.b_sum, self.b_n, self.t0 = None, np.zeros(4), 0, t

    def update(self, q_real, tau_na, t, qd_real=None):
        d = self.d
        d.qpos[:] = 0; d.qpos[:6] = q_real; d.qvel[:] = 0
        mujoco.mj_forward(self.m, d)
        g = d.qfrc_bias[:4].copy()
        vel = np.zeros(4) if qd_real is None else np.asarray(qd_real[:4], float)
        te = g - np.asarray(tau_na[:4], float)
        if self.recording:
            self.samples.append(np.r_[g, vel, te])
        if self.coef is not None:
            te = te - (self.coef[:, 0] * g + self.coef[:, 1] + self.coef[:, 2] * vel)
        if self.fric is not None:
            te = te - (self.fric[:, 0] * vel + self.fric[:, 1] * np.tanh(vel / V0))
        if self.base is None:
            if self.t0 is not None:
                self.b_sum += te; self.b_n += 1
                if t - self.t0 >= BASE_S and self.b_n:
                    self.base = self.b_sum / self.b_n
                    print(f"NA tau 기준(치우침) {np.round(self.base, 3)} N·m -> 이후 이 값을 뺌")
            return None
        self.tau_ext = te - self.base
        mujoco.mj_jacSite(self.m, d, self.jp, None, self.site)
        J = self.jp[:, :4]                              # 3x4
        A = J @ J.T + LAMBDA ** 2 * np.eye(3)
        F = np.linalg.solve(A, J @ self.tau_ext)        # J^T F = tau_ext 의 최소제곱 해
        # 움직임 저항 제거: 끝 속도(위치 차분, 저역통과) 방향으로, 측정된 저항 성분 이하만
        p = d.site_xpos[self.site].copy()
        if self.p_prev is not None and t > self.t_prev:
            v_raw = (p - self.p_prev) / (t - self.t_prev)
            a = 1 - np.exp(-2 * np.pi * DRAG_VEL_HZ * (t - self.t_prev))
            self.v_tip += a * (v_raw - self.v_tip)
        self.p_prev, self.t_prev = p, t
        vn = float(np.linalg.norm(self.v_tip))
        self.f_drag_comp = np.zeros(3)
        if self.drag and vn > 1e-3:
            u = self.v_tip / vn
            resist = -float(F @ u)                      # 움직임 반대 방향 성분 (+면 저항)
            amt = DRAG_GAIN * min(max(resist, 0.0), DRAG_B * vn, DRAG_MAX)
            self.f_drag_comp = amt * u
            F = F + self.f_drag_comp
        self.last_F = F
        return F

    def fit_save_fric(self):
        """보정 모드 끝 (2026-11-30): 움직일 때 저항만. 관절별 tau_ext = b + c*v + d*tanh(v/V0) 맞춤,
        b(자세·치우침)는 저장하지 않음 (기준 잡기가 뺌) -> 멈춰 있을 때 느낌은 그대로."""
        if len(self.samples) < 300:
            print(f"저항 보정: 샘플 {len(self.samples)}개 (약 {len(self.samples) / 62:.0f}초) - 너무 적어 저장 안 함 (20초 이상 움직여 주세요)")
            return
        S = np.array(self.samples); V, TE = S[:, 4:8], S[:, 8:12]
        fric = np.zeros((4, 2)); names = ["pan", "lift", "elbow", "wflex"]
        print("움직임 저항 보정 맞춤 (관절별 tau_ext = b + c*속도 + d*tanh(속도/0.05)):")
        for j in range(4):
            X = np.c_[np.ones(len(S)), V[:, j], np.tanh(V[:, j] / V0)]
            w, *_ = np.linalg.lstsq(X, TE[:, j], rcond=None)
            r = TE[:, j] - X @ w
            fric[j] = w[1:]
            mv = np.abs(V[:, j]) > 0.1
            print(f"  {names[j]:6s} c={w[1]:+.3f} N·m·s/rad, d={w[2]:+.3f} N·m | 움직이는 동안(>0.1rad/s) 치우침 std "
                  f"{(TE[mv, j] - w[0]).std() if mv.any() else float('nan'):.3f} -> {r[mv].std() if mv.any() else float('nan'):.3f}")
        json.dump({"fric": fric.tolist(), "n": len(S), "date": __import__("time").strftime("%Y-%m-%d %H:%M"),
                   "note": "real/tau_force.py: 움직일 때 저항 = c*v + d*tanh(v/0.05) (팔 4관절, v = 서보 속도 rad/s)"},
                  open(FRIC_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"저장: {FRIC_PATH}")

    def fit_save(self):
        """(예전) 보정 모드 끝: 관절별 tau_ext = a*g + b + c*vel 맞춤 후 저장."""
        if len(self.samples) < 300:
            print(f"헛힘 보정: 샘플 {len(self.samples)}개 (약 {len(self.samples) / 62:.0f}초) - 너무 적어 저장 안 함 (20초 이상 움직여 주세요)")
            return
        S = np.array(self.samples); G, V, TE = S[:, 0:4], S[:, 4:8], S[:, 8:12]
        coef = np.zeros((4, 3)); names = ["pan", "lift", "elbow", "wflex"]
        print("헛힘 보정 맞춤 (관절별 tau_ext = a*중력토크 + b + c*속도):")
        for j in range(4):
            X = np.c_[G[:, j], np.ones(len(S)), V[:, j]]
            w, *_ = np.linalg.lstsq(X, TE[:, j], rcond=None)
            r = TE[:, j] - X @ w
            coef[j] = w
            print(f"  {names[j]:6s} a={w[0]:+.3f} b={w[1]:+.3f} c={w[2]:+.3f}  치우침 std {TE[:, j].std():.3f} -> {r.std():.3f} N·m")
        json.dump({"coef": coef.tolist(), "n": len(S), "date": __import__("time").strftime("%Y-%m-%d %H:%M"),
                   "note": "real/tau_force.py: tau_ext(=g-tau_NA) 자유 운동 치우침 = a*g + b + c*vel (팔 4관절)"},
                  open(BIAS_PATH, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        print(f"저장: {BIAS_PATH}")
