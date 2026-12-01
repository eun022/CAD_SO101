"""
강성 추정 모듈 (2026-11-18, 강성 인지 파지 1단계). AI 없이 최소제곱

입력
  - 위치 p (1kHz): 접촉 방향으로 '들어간 정도' 스칼라 (m, 클수록 깊음)
      누르기: -(그리퍼 끝 z),  잡기: 움직이는 턱의 닫힘 거리 (그리퍼 관절 각도 -> 운동학)
  - 힘 f (저속, 예: 60Hz + 노이즈): 접촉 법선 방향 성분 (N), 측정 시각(t_cap)과 함께
모델 (힌지): f = k * max(0, p - p0)
  - p0 = 접촉(변형) 시작 위치 = 힘-깊이 곡선이 꺾이는 점, k = 강성 (N/m)
  - p0 후보 격자마다 k를 닫힌 해로 구해 제곱오차 최소 -> 접촉 전 샘플(힘 0)이 p0를 잡아 줌
접촉 구간: 최근 N_AVG개 평균 힘 > ON_N 이면 시작(히스테리시스), < OFF_N 이 OFF_S 넘게면 끝
  - 시작할 때 LOOKBACK_S 전 샘플부터 포함 (꺾이는 점 앞쪽 데이터)

    est = StiffnessEstimator()
    est.push_pos(t, p)            # 1kHz
    est.push_force(t_cap, f)      # 새 샘플이 올 때
    est.k, est.p0, est.k_std, est.active, est.episodes
"""
from collections import deque

import numpy as np


def hinge_fit(p, f, step=0.02e-3, min_in=3):
    """f = k*max(0, p-p0) 최소제곱. 반환 (k, p0, k_std, sse) 또는 None"""
    p, f = np.asarray(p, float), np.asarray(f, float)
    if len(p) < min_in + 2:
        return None
    n_c = int(min(600, max(2, (p.max() - p.min()) / step + 2)))
    P0 = np.linspace(p.min() - step, p.max(), n_c)
    H = np.maximum(0.0, p[None, :] - P0[:, None])      # 후보 x 샘플
    ok = (H > 0).sum(axis=1) >= min_in
    if not ok.any():
        return None
    H, P0 = H[ok], P0[ok]
    HH = (H * H).sum(axis=1)
    K = (H @ f) / HH
    SSE = float(f @ f) - K * (H @ f)                    # 최소제곱 해에서의 잔차 제곱합
    i = int(np.argmin(SSE))
    k, p0, hh, sse = float(K[i]), float(P0[i]), float(HH[i]), max(float(SSE[i]), 0.0)
    dof = max(len(p) - 2, 1)
    k_std = float(np.sqrt(sse / dof / hh))  # 잔차 분산 기준 k 표준오차 (p0 고정 가정)
    return k, p0, k_std, sse


PAD_T = 3.0e-3     # m, 패드 두께 기준 (패드가 움직일 수 있는 거리 = cube_params max_depth_mm)
EPS_FIT = 0.5      # 강성 맞춤에 쓰는 최대 변형률 (접촉점 뒤 0.5 x 3mm = 1.5mm까지만)
BOTTOM_RATIO = 2.5  # 뒤쪽 절반 기울기가 앞쪽 절반의 이 배수를 넘으면 '패드 바닥 닿음' -> 뒤쪽 제외
R2_MIN = 0.6       # 이보다 맞춤이 나쁘면 '다시 눌러 주세요'
R2_BIN = 6         # R2 계산 전에 연속 샘플 6개씩 평균
N_LIN_MIN = 6      # 접촉 직후 변형률 제한(1.5mm) 안의 샘플이 이보다 적으면 '너무 빨리 누름' (60Hz면 0.1초)
E_RANGE = (0.02, 3.0)  # MPa, 환산 영률이 이 밖이면 '다시 눌러 주세요'


def _line_slope(x, y):
    if len(x) < 4 or np.ptp(x) < 1e-6:
        return np.nan
    return float(np.polyfit(x, y, 1)[0])


def strain_limited_fit(p, f, d_max=EPS_FIT * PAD_T):
    """변형률 제한 힌지 맞춤 (2026-11-18):
    1) 전체 힌지 맞춤으로 접촉점 p0 -> 2) p0 + d_max 이내 샘플만 다시 맞춤 (2번 반복)
    3) 접촉 구간 앞쪽 절반/뒤쪽 절반 기울기 비교: 뒤쪽이 BOTTOM_RATIO배 넘게 가파르면 '패드 바닥 닿음' -> 앞쪽만으로 다시
    4) R2 = 1 - 잔차제곱합/전체제곱합 (맞춤에 쓴 샘플 기준)
    반환 dict(k, p0, k_std, r2, n, bottom) 또는 None
    (예전: 끝까지 누른 데이터 전체를 맞춤 -> 패드 한계 뒤 큐브 몸통을 누른 구간까지 들어가 1871~8162 N/m로 오판)"""
    p, f = np.asarray(p, float), np.asarray(f, float)
    r = hinge_fit(p, f)
    if r is None:
        return None
    bottom = False
    lim = d_max
    for _ in range(3):
        keep = p <= r[1] + lim
        r2_ = hinge_fit(p[keep], f[keep])
        if r2_ is None:
            break
        r = r2_
        c = keep & (p > r[1])
        dc = p[c] - r[1]
        s1 = _line_slope(dc[dc <= lim / 2], f[c][dc <= lim / 2])
        s2 = _line_slope(dc[dc > lim / 2], f[c][dc > lim / 2])
        if not bottom and np.isfinite(s1) and np.isfinite(s2) and s1 > 0 and s2 > BOTTOM_RATIO * s1:
            bottom, lim = True, lim / 2
    keep = p <= r[1] + lim
    k, p0, k_std, sse = r
    # R2는 6개(60Hz면 100ms)씩 평균 낸 값으로: 샘플 하나하나로 하면 노이즈 0.5N이 신호(soft 1~2N)보다 커서
    # 모델이 맞아도 R2가 0 근처 (2026-11-18 시험: soft -0.05, medium 0.2~0.46)
    pk, fk = p[keep], f[keep]
    nb = len(pk) // R2_BIN
    if nb >= 4:
        pb = pk[:nb * R2_BIN].reshape(nb, R2_BIN).mean(1)
        fb = fk[:nb * R2_BIN].reshape(nb, R2_BIN).mean(1)
        res = fb - k * np.maximum(0.0, pb - p0)
        sst = float(((fb - fb.mean()) ** 2).sum())
        r2 = 1 - float(res @ res) / sst if sst > 1e-12 else 0.0
    else:
        r2 = 0.0
    n_lin = int(((p > p0) & keep).sum())  # 접촉 직후 변형률 제한 안의 샘플 수 (빨리 누르면 1~2개)
    return dict(k=k, p0=p0, k_std=k_std, r2=float(r2), n=int(keep.sum()), bottom=bottom, n_lin=n_lin)


_UNIT = {}


def equiv_modulus(k, params_path=None):
    """누르기 강성 k (N/m) -> 환산 영률 E (MPa): k / (FEM 단위 곡선 0~1.5mm 기울기, N/(MPa m)).
    끝 위치로 잰 실효 강성이면 로봇/접촉의 직렬 컴플라이언스 때문에 실제보다 작게 나옴 (안전한 쪽)"""
    import json
    import os
    path = params_path or os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       "models", "cubes_teleop", "cube_params.json")
    if path not in _UNIT:
        P = json.load(open(path))
        c = P["curves"]["press"]
        x, y = np.array(c["depth_mm"]) * 1e-3, np.array(c["F1_N_per_MPa"])
        s = x <= EPS_FIT * PAD_T + 1e-9
        g = P["grip_total"]
        _UNIT[path] = (np.polyfit(x[s], y[s], 1)[0], np.array(g["closure_mm"]), np.array(g["F1_N_per_MPa"]))
    return k / _UNIT[path][0]


def grip_force_cap(E_MPa, eps_max=EPS_FIT, params_path=None):
    """잡는 힘 상한 = 그 영률로 양쪽 패드 닫힘이 eps_max x 두께가 될 때의 한쪽 힘 (FEM 잡기 곡선)
    = k x eps_max x 두께에 '누르기 -> 옆에서 잡기' 형상 차이(잡기 곡선/누르기 곡선, 약 0.36)를 곱한 것과 같음.
    (형상 차이 없이 k x eps x 두께를 그대로 쓰면 soft 옆 패드는 3mm에서도 0.53N이라 상한에 못 닿고 한계까지 찌그러짐)"""
    equiv_modulus(1.0, params_path)
    path = params_path or next(iter(_UNIT))
    _, cl, F1 = _UNIT[path]
    return float(E_MPa * np.interp(eps_max * PAD_T * 1e3, cl, F1))


class StiffnessEstimator:
    N_AVG = 6                  # 평균 낼 샘플 수 (60Hz면 100ms)
    OFF_S = 0.1
    LOOKBACK_S = 0.3
    HIST_S = 1.0

    def __init__(self, sigma=0.5):
        """sigma: 힘 노이즈 표준편차 추정값 (N). 시작 임계값 = 평균의 3시그마, 끝 = 그 절반
        (실제로는 아무것도 안 닿은 상태에서 잠깐 재서 정함)"""
        self.ON_N = max(0.2, 3 * sigma / np.sqrt(self.N_AVG))
        self.OFF_N = self.ON_N / 2
        self.reset()

    def reset(self):
        self.ph = deque()          # (t, p) 1kHz
        self.recent = deque()      # (t_cap, p_at_cap, f) 최근 HIST_S
        self.ep = []               # 지금 접촉 구간 샘플
        self.active = False
        self.t_low = None
        self.k = self.p0 = self.k_std = None
        self.r2, self.bottom, self.n_fit, self.n_lin = 0.0, False, 0, 0
        self.p0_guess = None  # 확실한 접촉 전 접촉면 추정 (누름 깊이 제한용)
        self.episodes = []         # 끝난 접촉마다 dict(t_on, t_off, k, p0, k_std, n)
        self.t_on = None

    def surface(self):
        """누름 깊이 제한에 쓸 접촉면 위치 (p 단위): 확실하면 p0, 아니면 미리 추정한 p0_guess, 없으면 None"""
        return self.p0 if (self.active and self.p0 is not None) else self.p0_guess

    def _p_at(self, tc):
        for tt, pp in reversed(self.ph):
            if tt <= tc + 1e-9:
                return pp
        return self.ph[0][1] if self.ph else 0.0

    def push_pos(self, t, p):
        self.ph.append((t, float(p)))
        while self.ph and self.ph[0][0] < t - self.HIST_S:
            self.ph.popleft()

    def push_force(self, t_cap, f):
        s = (t_cap, self._p_at(t_cap), float(f))
        self.recent.append(s)
        while self.recent and self.recent[0][0] < t_cap - self.HIST_S:
            self.recent.popleft()
        favg = np.mean([r[2] for r in list(self.recent)[-self.N_AVG:]])
        # 접촉면 미리 추정 (2026-11-18): '확실한 접촉'(평균 > 3시그마) 전에도 최근 1초 힌지 맞춤이 그럴듯하면 p0_guess 갱신
        # -> 누름 깊이 제한을 일찍 걸 수 있음 (확실해진 뒤에만 걸면 soft는 이미 패드 2.55mm = 85%까지 들어감)
        if not self.active and len(self.recent) >= 12 and len(self.recent) % 2 == 0:
            rr = hinge_fit([r[1] for r in self.recent], [r[2] for r in self.recent])
            if rr is not None and rr[0] > 0 and rr[0] / max(rr[2], 1e-9) > 3.0 and favg > self.ON_N / 2:
                # 최신 추정 (처음엔 '가장 얕은 값'을 유지했는데, 다가가는 중 노이즈로 생긴 엉뚱하게 높은 접촉면이 남아
                # 로봇 목표를 3cm 위로 끌어올려 튕김, 2026-11-18 teleop_cube_20261118_175450.csv)
                self.p0_guess = rr[1]
        if not self.active:
            if len(self.recent) >= self.N_AVG and favg > self.ON_N:
                self.active, self.t_low, self.t_on = True, None, t_cap
                self.ep = [r for r in self.recent if r[0] >= t_cap - self.LOOKBACK_S]
                self._update()
            return
        self.ep.append(s)
        if favg < self.OFF_N:
            self.t_low = t_cap if self.t_low is None else self.t_low
            if t_cap - self.t_low > self.OFF_S:
                self._update()
                self.episodes.append(dict(t_on=self.t_on, t_off=t_cap, k=self.k, p0=self.p0, k_std=self.k_std,
                                          n=len(self.ep), r2=self.r2, bottom=self.bottom, n_lin=self.n_lin))
                self.active = False
                return
        else:
            self.t_low = None
        self._update()

    def _update(self):
        r = strain_limited_fit([e[1] for e in self.ep], [e[2] for e in self.ep])
        if r is not None:
            self.k, self.p0, self.k_std = r["k"], r["p0"], r["k_std"]
            self.r2, self.bottom, self.n_fit, self.n_lin = r["r2"], r["bottom"], r["n"], r["n_lin"]

    def result(self):
        """눌러 보기 결과: 가장 긴 접촉 구간 (진행 중 포함). 반환 dict(k, p0, k_std, r2, bottom, E, valid, why) 또는 None"""
        eps = list(self.episodes)
        if self.active and self.k is not None:
            eps.append(dict(k=self.k, p0=self.p0, k_std=self.k_std, r2=self.r2, bottom=self.bottom, n=len(self.ep),
                            n_lin=self.n_lin))
        eps = [e for e in eps if e.get("k") is not None]
        if not eps:
            return None
        e = dict(max(eps, key=lambda e: e["n"]))
        e["E"] = equiv_modulus(e["k"]) if e["k"] > 0 else 0.0
        why = []
        if e.get("n_lin", 0) < N_LIN_MIN:
            why.append(f"너무 빨리 누름 - 접촉 직후 데이터 {e.get('n_lin', 0)}개 < {N_LIN_MIN}, 더 천천히 눌러 주세요")
        if e["r2"] < R2_MIN:
            why.append(f"R2 {e['r2']:.2f} < {R2_MIN}")
        if not (E_RANGE[0] <= e["E"] <= E_RANGE[1]):
            why.append(f"환산 영률 {e['E']:.3f} MPa 범위({E_RANGE[0]}~{E_RANGE[1]}) 밖")
        e["valid"], e["why"] = not why, ", ".join(why)
        return e
