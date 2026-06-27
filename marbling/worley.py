"""
worley.py
=========
Worley(셀룰러) 노이즈 / 보로노이 경계.

클로드의견 PDF 가 '1순위 뼈대'로 꼽은 알고리즘. 공간에 흩뿌린 feature point
들에 대해 각 좌표에서 가장 가까운 점(F1)과 두 번째로 가까운 점(F2)을 구한다.
  - F1            : 셀 내부 거리장 (지방 덩어리 채우기)
  - F2 - F1       : 셀 경계에서 0 에 가까워지는 값 → 능선(ridge) = 다발 사이를
                    채운 지방 막(근주막)에 대응. 마블링 '그물망'의 핵심.

추가로 두 가지를 지원한다 (클로드의견):
  - 비등방(anisotropic) 거리: 좌표축을 스케일해서 셀이 결 방향으로 길쭉해짐.
  - 계층적(hierarchical) Worley: 굵은 셀 + 그 안의 잔 셀.

대규모 voxel grid 에서도 빠르도록 scipy 의 KD-Tree 로 최근접 질의를 한다.
"""

import numpy as np
from scipy.spatial import cKDTree


def scatter_feature_points(shape, density, seed, jitter=1.0):
    """grid 안에 feature point 를 (대략) 균일하게 흩뿌린다.

    완전 random uniform 으로 점을 뿌리면 뭉치고 비는 곳이 생겨 보로노이
    셀 크기가 들쭉날쭉해진다. 그래서 정규 격자 위에 점을 놓고 jitter 로
    흔드는 'jittered grid' 방식을 쓴다 (셀 크기가 고르면서도 자연스러움).

    - density: 축당 격자 칸 수가 아니라 '단위 길이당 점 개수' 느낌의 스칼라.
    - jitter : 0 = 완전 정규격자, 1 = 칸 크기만큼 최대로 흔듦.
    반환: (N,3) float 좌표 (voxel index 공간).
    """
    nz, ny, nx = shape
    rng = np.random.default_rng(seed)
    # 축별 셀 개수 (점 개수의 세제곱근 비율로)
    cells = np.maximum(np.round(np.array([nz, ny, nx]) * density).astype(int), 1)
    cz, cy, cx = cells
    gz, gy, gx = np.meshgrid(
        np.arange(cz), np.arange(cy), np.arange(cx), indexing="ij"
    )
    base = np.stack([gz.ravel(), gy.ravel(), gx.ravel()], axis=1).astype(np.float64)
    # 각 칸의 중심으로 이동 후 jitter
    step = np.array([nz / cz, ny / cy, nx / cx])
    pts = (base + 0.5) * step
    pts += (rng.random(pts.shape) - 0.5) * step * jitter
    return pts


def worley_f1f2(coords, points, anisotropy=(1.0, 1.0, 1.0), workers=-1):
    """coords (M,3) 각 점에 대해 F1, F2 (가장 가까운/두번째 거리)를 구한다.

    anisotropy: (sz, sy, sx). 거리 계산 전에 좌표를 이 비율로 스케일한다.
        예) x 축을 0.5 로 줄이면 x 방향으로 더 멀어야 '가까운' 것으로 쳐서
        셀이 x 방향으로 길쭉해진다 → 근육 결 방향성 부여.
    반환: (F1, F2) 각각 (M,) 배열.
    """
    aniso = np.asarray(anisotropy, dtype=np.float64)
    tree = cKDTree(points * aniso)
    dist, _ = tree.query(coords * aniso, k=2, workers=workers)
    f1 = dist[:, 0]
    f2 = dist[:, 1]
    return f1, f2


def worley_volume(shape, density, seed, anisotropy=(1.0, 1.0, 1.0), jitter=1.0):
    """grid 전체에 대해 F1, F2 볼륨을 계산해서 반환.

    반환: dict(f1, f2, edges) — 모두 shape 형태의 3D 배열.
        edges = F2 - F1 을 [0,1] 로 정규화한 '경계 능선' (지방 막 후보).
        값이 0 에 가까울수록 셀 경계(=막)에 가깝다 → 반전해서 막을 표현.
    """
    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    coords = np.stack([zz.ravel(), yy.ravel(), xx.ravel()], axis=1).astype(np.float64)

    pts = scatter_feature_points(shape, density, seed, jitter=jitter)
    f1, f2 = worley_f1f2(coords, pts, anisotropy=anisotropy)

    f1 = f1.reshape(shape)
    f2 = f2.reshape(shape)
    diff = f2 - f1                      # 경계에서 0
    # 막(membrane) = 경계 근처에서 1 이 되도록 변환.
    d = diff / (np.percentile(diff, 95) + 1e-9)
    membrane = np.clip(1.0 - d, 0.0, 1.0)
    return {"f1": f1, "f2": f2, "edges": membrane}


def hierarchical_worley(shape, seed, anisotropy=(1.0, 1.0, 1.0),
                        coarse_density=0.04, fine_density=0.10,
                        coarse_weight=0.65, fine_weight=0.35):
    """계층적 Worley: 굵은 셀(coarse) + 잔 셀(fine) 의 경계 막을 합성.

    실제 근육의 '다발(fascicle) 안에 소다발' 구조를 흉내낸다.
    굵은 막이 메인 지방 줄기, 잔 막이 그 안의 미세 그물망 역할.
    반환: shape 형태의 [0,1] membrane 볼륨.
    """
    coarse = worley_volume(shape, coarse_density, seed,
                           anisotropy=anisotropy)["edges"]
    fine = worley_volume(shape, fine_density, seed + 777,
                         anisotropy=anisotropy)["edges"]
    m = coarse_weight * coarse + fine_weight * fine
    return np.clip(m, 0.0, 1.0)
