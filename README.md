# CAD_SO101

NeuralActuator 기반 센서리스 햅틱 텔레오퍼레이션: SO-101 (MuJoCo 시뮬레이션) + Haply Minverse.
자세한 진행 기록과 결정 사항은 [CLAUDE.md](CLAUDE.md)에 있습니다. 1차 결과 보고서: [docs/report_1st_2026-12-14.md](docs/report_1st_2026-12-14.md)

## 현재 상태 (1차 완성본, 2026-12-14)

실물 데모: `python na/server.py`(neural_actuator 환경) 실행 후 `python teleop/run.py --real COM10 --force-src sim`

| 기능 | 상태 | 힘/판단의 출처 |
|---|---|---|
| Minverse -> 시뮬 SO-101 -> 실물 SO-101 위치 추종 (멀티턴, 목줄 20°, 관절 1 rad/s) | 됨 | - |
| 실물 받침대(앞 16.5~31.5cm, 폭 22cm, 높이 7cm)를 시뮬에 넣고 누르면 Minverse에 반발력 | 됨 (떨림 없음) | **시뮬 형상** (고정 평면 스프링 + 감쇠) - NA 아님 |
| 실물로 물체를 잡고 들면 Minverse에 무게 | 됨 (120g 물체 "잘 느껴짐") | **NeuralActuator** 무게 출력 (b 직전 기준, 데모는 x5 = `--na-weight-gain 5`, 코드 기본 x2.0) |
| NA 힘 조절 잡기: 말랑한 물체는 살살, 무거운 물체는 꽉 | 됨 (말랑 TPU 물체 덜 찌그러짐, 120g 꽉 쥠) | 그리퍼 서보 속도(닿음) + **NeuralActuator** 무게(꽉 쥘지) |
| 실물로 누르는/부딪히는 힘을 NA로 추정해 Minverse에 | **안 됨** | NA(SO-101 체크포인트)는 페이로드 무게만 학습 - 누름에 반응 없음 |
| 좌우(yaw) 방향 반영 | 안 됨 | SO-101이 5축이라 불가 (팔 평면 밖 각도 중앙 12°) |
| 저속 힘 렌더링 4종 비교 (ZOH/보간/외삽/로컬 접촉 모델) | 시뮬 오프라인 비교까지 | 실물 데모에는 아직 선정 방법 미적용 |

NA 힘 조절 잡기 동작 (`real/follower.py` `_grip_step_adapt`):
1. 그리퍼 힘 한계 15%로 닫음 (빈손으로 닫히는 데 약 11% -> 물체에 닿으면 눈에 띄게 느려짐)
2. 그 잡기에서 잰 자유 닫힘 속도 평균 - 4σ 밑으로 약 50ms = 닿음 -> 그 자리에서 1°만 더 조이고 멈춤
3. b 동안 NA 입력의 그리퍼 채널을 b 직전 값으로 고정 (안 하면 NA가 그리퍼 쥐는 부하를 무게로 읽음)
4. 잡은 뒤 0.5초 NA 흔들림으로 문턱 = max(0.2N, 평균 + 3σ), 들어서 NA 무게가 문턱을 0.3초 넘으면 24%로 꽉 (그리퍼 과부하 보호 25% 아래)

알려진 한계: 관절 캘리브레이션 오차로 실물 끝이 시뮬 접촉 위치와 2~4cm 어긋남, NA 무게는 자세에 따라 흔들림(높이 들면 줄어듦), 120g 이하/200~500g 학습 범위 밖 물체는 부정확할 수 있음.
다음 과제: 받침대에 닿기 직전 기준을 뺀 NA 관절 토크 출력으로 누르는 힘 렌더링 시도.

## 폴더

| 폴더 | 내용 |
|---|---|
| `teleop/` | Minverse로 MuJoCo SO-101 조작 + 힘 피드백 (`run.py`) |
| `render/` | 저속 힘 렌더링 4종 오프라인 비교 (ZOH, 선형 보간, 외삽, 로컬 접촉 모델) |
| `grasp/` | 강성 인지 파지: 강성 추정, 강성 기반 그리퍼 제어 |
| `na/` | NeuralActuator 추론 서버, 시뮬레이션 텔레메트리 |
| `real/` | 실물 SO-101 (Feetech 버스, 시뮬 따라가기 + 잡기, NA 관절 토크 힘) |
| `calib/` | Minverse/스타일러스 측정, 작업공간 매핑, 받침대 높이(`table_height.py`), 그리퍼 쥐기 측정(`grip_probe.py`) |
| `models/` | MuJoCo 장면과 FEM 큐브 |
| `cube_pkg/` | FEM 큐브 패키지 (받은 파일, 수정하지 않음) |
| `config/` | 측정/보정 값 (JSON) |

`data/`(실행 기록, 그래프)는 저장소에 넣지 않습니다. 스크립트를 실행하면 다시 생깁니다.

## 따로 받아야 하는 것 (저장소에 없음)

```bash
# MuJoCo Menagerie SO-101 (Apache 2.0) -> models/mujoco_menagerie/robotstudio_so101/
git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git models/mujoco_menagerie
git -C models/mujoco_menagerie sparse-checkout set robotstudio_so101

# NeuralActuator (MIT) -> external/Dynamics-Modeling/NeuralActuator/
git clone --filter=blob:none --sparse https://github.com/Frank-ZY-Dou/Dynamics-Modeling.git external/Dynamics-Modeling
git -C external/Dynamics-Modeling sparse-checkout set NeuralActuator
# 체크포인트: Hugging Face frankzydou/NeuralActuator 의 so101_weight*.pkl -> external/Dynamics-Modeling/NeuralActuator/checkpoints/
```

실물 SO-101 캘리브레이션: `real/bus.py`는 LeRobot 캘리브레이션(`~/.cache/huggingface/lerobot/calibration/robots/so_follower/so101_follower.json`)을 먼저 찾고, 없으면 저장소의 `config/so101_follower.json`(같은 로봇 사본)을 씁니다.

## 환경

- `cad2026` (Python 3.12): mujoco 3.17.0, numpy, matplotlib, websockets - 시뮬레이션, 텔레오퍼레이션, 비교
- `neural_actuator` (Python 3.10): jax (CPU), flax, mujoco-mjx - NeuralActuator 서버만 (Windows에서 긴 경로가 꺼져 있으면 `orbax-checkpoint==0.11.15`)
- 실물: `cad2026`에 pyserial, feetech-servo-sdk

## 실행 (프로젝트 루트에서)

```powershell
python teleop/run.py --force-src sim   # 조작 + 힘 피드백 (Minverse 힘 출력 - 장치를 잡은 상태에서)
python teleop/run.py --real COM10 --force-src sim --na-weight-gain 5   # 실물 데모 (NA 서버 먼저, --na-weight-gain, --no-platform)
python render/dataset.py               # (3) 비교용 데이터 생성
python render/compare.py               # 렌더링 4종 비교
python grasp/eval_stiffness.py         # 강성 추정 정확도
python grasp/eval_grip.py              # 그리퍼 제어 비교
```
