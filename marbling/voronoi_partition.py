"""
voronoi_partition.py
====================
Voronoi — 공간 분할 (초안 PDF 6-4).

지방 seed 들을 기준으로 3차원 공간을 분할한다. 각 voxel 은 가장 가까운
seed 의 영향권에 할당되며, 이를 통해 지방 네트워크의 '성장 범위'를 정의한다.

여기서도 Worley 와 똑같이 F1/F2 를 쓴다. 차이는 feature point 가 random
이 아니라 '클러스터링으로 뽑은 실제 지방 seed' 라는 점 — 그래서 입력
이미지(테스트케이스)의 지방 분포를 따라가는 보로노이가 된다.

비등방(anisotropic) 거리도 지원한다(클로드의견): 결 방향으로 셀을 늘린다.
"""

import numpy as np
from scipy.spatial import cKDTree


def voronoi_fields(shape, seeds, anisotropy=(1.0, 1.0, 1.0), workers=-1):
    """seed 기반 Voronoi 의 F1, F2, region label 을 계산.

    반환 dict:
      - f1, f2 : 가장 가까운/두번째 seed 까지 거리 (shape 배열)
      - region : 각 voxel 이 속한 seed index (shape 배열, int)
      - membrane: F2-F1 기반 셀 경계 막 [0,1] — seed 사이의 굵은 지방 줄기.
    """
    nz, ny, nx = shape
    if len(seeds) < 2:
        # seed 가 너무 적으면 분할 의미가 없다.
        zero = np.zeros(shape)
        return {"f1": zero, "f2": zero.copy(),
                "region": np.zeros(shape, int), "membrane": zero.copy()}

    aniso = np.asarray(anisotropy, dtype=np.float64)
    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    coords = np.stack([zz.ravel(), yy.ravel(), xx.ravel()], axis=1).astype(np.float64)

    tree = cKDTree(seeds * aniso)
    dist, idx = tree.query(coords * aniso, k=2, workers=workers)
    f1 = dist[:, 0].reshape(shape)
    f2 = dist[:, 1].reshape(shape)
    region = idx[:, 0].reshape(shape)

    diff = (f2 - f1)
    d = diff / (np.percentile(diff, 90) + 1e-9)
    membrane = np.clip(1.0 - d, 0.0, 1.0)   # 경계에서 1
    return {"f1": f1, "f2": f2, "region": region, "membrane": membrane}
