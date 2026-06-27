"""
blobs.py
========
지방 seed 덩어리(blob) 생성 — 마블링의 '주력' 패턴.

피드백 반영: 마블링은 능선/가지가 아니라 'seed에서 자란 덩어리들이 연결된 것'.
각 지방 seed 에 **근섬유 방향으로 늘어난 타원형(anisotropic) gaussian 덩어리**를
깔고, 이것들이 겹치고 이어지면서 마블링의 큰 구조가 만들어진다.

  - 구형보다 타원형: 결(grain) 방향 반경 r_along > 수직 반경 r_perp
  - seed 방향: 각 seed 위치의 결 방향장으로 회전
  - 크기 불규칙: seed 마다 약간씩 다른 크기

distance field / 두께 부여를 명시적으로 안 해도, gaussian 자체가 부드러운
두께 있는 덩어리를 만든다 (선이 아니라 면적).
"""

import numpy as np


def _sample_grain(grain, z, y, x):
    vz, vy, vx = grain
    nz, ny, nx = vz.shape
    z = int(np.clip(round(z), 0, nz - 1))
    y = int(np.clip(round(y), 0, ny - 1))
    x = int(np.clip(round(x), 0, nx - 1))
    g = np.array([vz[z, y, x], vy[z, y, x], vx[z, y, x]])
    n = np.linalg.norm(g)
    return g / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])


def seed_blob_field(shape, seeds, grain, r_along=8.0, r_perp=3.2,
                    size_jitter=0.35, seed=0):
    """seed 들에 근섬유 방향으로 늘어난 타원형 gaussian 덩어리를 깐다.

    반환: [0,1] density 볼륨 (덩어리들의 max-합성).
    파라미터:
      - r_along : 결 방향 반경 (크게 = 결 따라 길쭉한 지방)
      - r_perp  : 결 수직 반경 (작게 = 가는 폭)
      - size_jitter : seed 별 크기 랜덤 변동폭
    """
    vol = np.zeros(shape, dtype=np.float64)
    nz, ny, nx = shape
    rng = np.random.default_rng(seed)

    for s in seeds:
        g = _sample_grain(grain, s[0], s[1], s[2])
        # seed 별 크기 변동
        ra = r_along * (1.0 + size_jitter * (rng.random() - 0.5) * 2)
        rp = r_perp * (1.0 + size_jitter * (rng.random() - 0.5) * 2)
        ra = max(ra, 1.5); rp = max(rp, 1.0)

        R = int(np.ceil(max(ra, rp) * 2.2))   # 로컬 박스 반경
        cz, cy, cx = s
        z0, z1 = max(0, int(cz) - R), min(nz, int(cz) + R + 1)
        y0, y1 = max(0, int(cy) - R), min(ny, int(cy) + R + 1)
        x0, x1 = max(0, int(cx) - R), min(nx, int(cx) + R + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue

        zz, yy, xx = np.meshgrid(
            np.arange(z0, z1) - cz, np.arange(y0, y1) - cy,
            np.arange(x0, x1) - cx, indexing="ij")
        # 결 방향 성분(along) / 수직 성분(perp) 분해
        along = zz * g[0] + yy * g[1] + xx * g[2]
        dist2 = zz * zz + yy * yy + xx * xx
        perp2 = np.clip(dist2 - along * along, 0, None)
        val = np.exp(-(along * along / (ra * ra) + perp2 / (rp * rp)))

        sub = vol[z0:z1, y0:y1, x0:x1]
        np.maximum(sub, val, out=sub)

    return vol
