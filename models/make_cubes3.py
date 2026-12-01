"""
강성 3종 큐브 장면용 파일 만들기 (2026-11-18)

1) cube_pkg/make_cubes.py로 models/cubes_teleop/ 생성 (한 개 장면용, 위치 0.25 0 0.05)
2) 이 스크립트: 그 파일을 복사해 위치/회전만 바꿔 models/cubes_teleop3/ 에 저장 (왼쪽 +y soft, 가운데 medium, 오른쪽 -y hard)
   양옆은 로봇 받침을 바라보게 z축 회전 (라디안: Menagerie가 compiler angle="radian")

v2 (2026-11-18): 강성 약 500 / 2500 / 10000 N/m
  python cube_pkg/make_cubes.py --targets 1.0 5.0 20.0 --pos 0.25 0 0.05 --out models/cubes_teleop
  python models/make_cubes3.py
(v1 = 예전 1.0 / 2.0 / 3.5 N at 2mm, 약 500 / 1000 / 1800 N/m: models/cubes_teleop_v1/)
"""
import math
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
POS = {"soft": (0.25, 0.05, 0.05), "medium": (0.25, 0.0, 0.05), "hard": (0.25, -0.05, 0.05)}

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "cubes_teleop3"), exist_ok=True)
    for lv, (x, y, z) in POS.items():
        t = open(os.path.join(HERE, "cubes_teleop", f"cube_{lv}.xml"), encoding="utf-8").read()
        th = math.atan2(y, x)
        rot = f' euler="0 0 {th:.4f}"' if abs(th) > 1e-9 else ""
        t, n = re.subn(rf'(<body name="cube_{lv}" pos=")[^"]*(")', rf"\g<1>{x:g} {y:g} {z:g}\2{rot}", t)
        assert n == 1
        t = (f"<!-- make_cubes3.py: models/cubes_teleop/cube_{lv}.xml 복사본, 위치 ({x:g} {y:g} {z:g}), "
             f"z축 회전 {th:.4f} rad (로봇 받침을 바라보게) -->\n") + t
        open(os.path.join(HERE, "cubes_teleop3", f"cube_{lv}.xml"), "w", encoding="utf-8").write(t)
        print(lv, (x, y, z), round(th, 4))
