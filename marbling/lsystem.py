"""
lsystem.py
==========
L-System 기반 지방 네트워크 성장 (초안 PDF 6-5) + 공간 식민화 느낌의 잔가지.

L-System 은 반복 규칙으로 프랙탈 가지 구조를 만드는 알고리즘이다. 본 구현은
형식문법 대신 '확률적 turtle 분기'로 같은 원리를 3D voxel 공간에 풀어낸다:

  규칙(생성규칙에 해당):
    F  : 현재 방향으로 한 스텝 전진하며 지방을 deposit
    +/-: 결 방향장(grain field)을 따라 방향을 살짝 틀기
    [ ]: 분기 — 가지가 갈라짐 (depth+1)

  - 가지 레벨(depth)이 깊어질수록 두께(radius)·지방 deposit 을 낮춘다.
  - Perlin noise 로 두께/방향/끊김(break)을 변조한다 (초안 6-6, perlin.py 연계).
  - 진행 방향은 domain_warp.grain_direction_field 의 결을 따른다 → 한쪽으로
    흐르는 마블링.

결과는 '지방 줄기 골격'을 그려 넣은 [0,1] density 볼륨이다. 이후 compositing
단계에서 Worley 그물망/잔디테일과 합성된다.
"""

import numpy as np
from .noise import make_perm, perlin3


def _deposit_sphere(vol, center, radius, amount):
    """vol 의 center(z,y,x) 위치에 반지름 radius 의 부드러운 구를 더한다.
    경계로 갈수록 약해지는 falloff 로 줄기 가장자리를 매끄럽게."""
    nz, ny, nx = vol.shape
    cz, cy, cx = center
    r = int(np.ceil(radius))
    z0, z1 = max(0, int(cz) - r), min(nz, int(cz) + r + 1)
    y0, y1 = max(0, int(cy) - r), min(ny, int(cy) + r + 1)
    x0, x1 = max(0, int(cx) - r), min(nx, int(cx) + r + 1)
    if z0 >= z1 or y0 >= y1 or x0 >= x1:
        return
    zz, yy, xx = np.meshgrid(
        np.arange(z0, z1), np.arange(y0, y1), np.arange(x0, x1), indexing="ij"
    )
    dist = np.sqrt((zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2)
    falloff = np.clip(1.0 - dist / max(radius, 1e-6), 0.0, 1.0)
    sub = vol[z0:z1, y0:y1, x0:x1]
    np.maximum(sub, falloff * amount, out=sub)   # 겹쳐도 가장 진한 값 유지


def _sample_grain(grain, pos):
    """결 방향장에서 pos(z,y,x) 위치의 방향벡터를 최근접 샘플링."""
    vz, vy, vx = grain
    nz, ny, nx = vz.shape
    z = int(np.clip(round(pos[0]), 0, nz - 1))
    y = int(np.clip(round(pos[1]), 0, ny - 1))
    x = int(np.clip(round(pos[2]), 0, nx - 1))
    return np.array([vz[z, y, x], vy[z, y, x], vx[z, y, x]])


def grow_fat_network(
    shape,
    seeds,
    grain,
    seed=0,
    max_depth=4,
    steps_per_branch=22,
    step_len=1.6,
    start_radius=2.6,
    radius_decay=0.62,
    deposit=0.9,
    deposit_decay=0.7,
    branch_prob=0.16,
    max_children=2,
    wander=0.45,
    branch_angle=0.9,
    break_freq=0.06,
    max_total_branches=20000,
):
    """seed 들에서 출발하는 확률적 L-System 분기로 지방 네트워크 density 볼륨 생성.

    파라미터(모두 마블링 형태를 좌우하는 손잡이):
      - max_depth        : 최대 가지 분기 깊이
      - steps_per_branch : 한 가지가 전진하는 스텝 수
      - step_len         : 한 스텝 길이(voxel)
      - start_radius     : 1차 줄기 두께, depth 마다 radius_decay 곱
      - deposit          : 지방 deposit 강도, depth 마다 deposit_decay 곱
      - branch_prob      : 스텝마다 가지가 갈라질 확률
      - wander           : 결 방향에 섞는 random 방향 비율(클수록 구불구불)
      - break_freq       : Perlin 끊김 변조 주파수 (가지가 끊겨 미세 마블 형성)
    반환: [0,1] density 볼륨.
    """
    vol = np.zeros(shape, dtype=np.float64)
    rng = np.random.default_rng(seed)
    perm = make_perm(seed + 4096)
    nz, ny, nx = shape

    # --- 끊김/두께 변조 noise 를 grid 전체에 한 번만 vectorize 계산 ---
    # (예전엔 스텝마다 단일점 perlin3 호출 → 파이썬 오버헤드로 매우 느렸다.
    #  미리 볼륨으로 만들어 두고 정수 인덱스로 샘플하면 수십 배 빠르다.)
    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    break_vol = perlin3(zz * break_freq, yy * break_freq, xx * break_freq, perm)
    rad_vol = 0.75 + 0.5 * (0.5 + 0.5 * perlin3(
        zz * 0.15, yy * 0.15, xx * 0.15, perm))

    def _sample_vol(v, p):
        return v[int(p[0]), int(p[1]), int(p[2])]

    # 스택 기반 성장 (L-System 의 [ ] 분기를 명시적 스택으로). 각 항목은 하나의 가지.
    # (위치, 방향, depth, 남은스텝, radius, deposit)
    stack = []
    for s in seeds:
        d0 = _sample_grain(grain, s)
        stack.append([np.array(s, float), d0, 0, steps_per_branch,
                      start_radius, deposit])

    total = 0
    while stack and total < max_total_branches:
        pos, direction, depth, steps_left, radius, dep = stack.pop()
        total += 1

        for _ in range(steps_left):
            # --- 끊김(break): Perlin 값이 임계 아래면 이 가지를 종료 ---
            # 가지 레벨이 깊을수록 더 잘 끊기게 임계를 올린다 (초안 6-6).
            bn = _sample_vol(break_vol, pos)
            break_thresh = -0.35 + 0.12 * depth
            if bn < break_thresh:
                break

            # --- 방향 갱신: 결 방향 + random wander, 부드럽게 섞기 ---
            g = _sample_grain(grain, pos)
            rnd = rng.normal(size=3)
            rnd /= np.linalg.norm(rnd) + 1e-9
            new_dir = (1 - wander) * g + wander * rnd
            # 이전 방향과 섞어 급격한 꺾임 방지 (관성)
            direction = 0.6 * new_dir + 0.4 * direction
            direction /= np.linalg.norm(direction) + 1e-9

            # --- 전진 + deposit (F) ---
            pos = pos + direction * step_len
            if not (0 <= pos[0] < shape[0] and 0 <= pos[1] < shape[1]
                    and 0 <= pos[2] < shape[2]):
                break
            # radius 를 Perlin 으로 살짝 변조 → 두께가 들쭉날쭉 (초안 6-6)
            rmod = _sample_vol(rad_vol, pos)
            _deposit_sphere(vol, pos, radius * rmod, dep)

            # --- 분기 ([ ]): 새 가지를 스택에 push ---
            if depth < max_depth and rng.random() < branch_prob:
                n_child = rng.integers(1, max_children + 1)
                for _c in range(n_child):
                    # 분기 방향: 현재 방향에서 '작은' 각도로만 틀기 (나뭇가지 방지).
                    # branch_angle 이 작을수록 결을 따라 살짝 갈라진다.
                    perturb = rng.normal(size=3)
                    perturb /= np.linalg.norm(perturb) + 1e-9
                    child_dir = direction + branch_angle * perturb
                    child_dir /= np.linalg.norm(child_dir) + 1e-9
                    stack.append([
                        pos.copy(), child_dir, depth + 1,
                        max(4, int(steps_per_branch * 0.7)),
                        radius * radius_decay, dep * deposit_decay,
                    ])
    return np.clip(vol, 0.0, 1.0)
