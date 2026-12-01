"""실물 SO-101 관절각을 읽어 MuJoCo 화면에 그대로 보여 줌 (읽기 전용, 토크 꺼짐 유지).
실행: python real/mirror.py [--port COM19]
손으로 실물 팔을 움직이며 화면 속 팔이 같은 모양/같은 방향으로 움직이는지 확인."""
import os, sys, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import numpy as np
import mujoco, mujoco.viewer
from real.bus import SO101Bus, NAMES

ap = argparse.ArgumentParser(); ap.add_argument("--port", default="COM19"); a = ap.parse_args()
m = mujoco.MjModel.from_xml_path(os.path.join(ROOT, "models", "so101_scene_1khz.xml"))
d = mujoco.MjData(m)
bus = SO101Bus(a.port)
bus.torque_off_all()
jr = np.array([m.joint(n).range for n in NAMES])
print("실물 -> 화면 미러링 시작 (창을 닫으면 끝). 토크는 모두 꺼짐.")
t_print = 0
try:
    with mujoco.viewer.launch_passive(m, d) as v:
        while v.is_running():
            q = bus.read_q()
            if np.all(np.isfinite(q)):
                d.qpos[:6] = q; mujoco.mj_forward(m, d)
                v.sync()
                if time.time() - t_print > 1.0:
                    t_print = time.time()
                    out = ["!" if (q[k] < jr[k, 0] - 0.05 or q[k] > jr[k, 1] + 0.05) else " " for k in range(6)]
                    print("  ".join(f"{n[:8]:8s}{np.degrees(q[k]):+6.0f}{out[k]}" for k, n in enumerate(NAMES)), flush=True)
            time.sleep(0.02)
finally:
    bus.close()
