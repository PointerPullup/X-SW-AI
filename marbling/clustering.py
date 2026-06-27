"""
clustering.py
=============
Clustering — 지방 Seed 추출 (초안 PDF 6-3).

지방세포일 확률이 높은 voxel 들을 군집화하고, 각 군집의 대표점을 지방 seed
로 뽑는다. 이 seed 들이 이후 Voronoi 공간 분할과 L-System 가지 성장의
시작점이 된다.

초안의 후보 알고리즘:
  - Connected Component Labeling  (scipy.ndimage.label)  ← 기본 구현
  - DBSCAN                        (sklearn)               ← 옵션 구현
  - HDBSCAN                                               (의존성 무거워 생략)
"""

import numpy as np
from scipy import ndimage


def extract_seeds_connected_components(fat_prob, threshold=0.6, min_size=8):
    """확률 임계값으로 이진화 → 연결 요소 라벨링 → 각 요소의 무게중심을 seed 로.

    - threshold: 지방으로 간주할 확률 컷오프.
    - min_size : 이 voxel 수보다 작은 잡음 군집은 버린다.
    반환: (K,3) seed 좌표(z,y,x, float), 그리고 라벨 볼륨.
    """
    mask = fat_prob >= threshold
    # 26-이웃 연결성 (3D 대각 포함) — 지방 덩어리는 대각으로도 이어진다고 본다.
    structure = np.ones((3, 3, 3), dtype=int)
    labels, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return np.zeros((0, 3)), labels

    # 각 라벨의 크기와 무게중심
    sizes = ndimage.sum(np.ones_like(mask), labels, index=np.arange(1, n + 1))
    centroids = ndimage.center_of_mass(
        fat_prob, labels, index=np.arange(1, n + 1)
    )
    centroids = np.array(centroids)
    keep = sizes >= min_size
    return centroids[keep], labels


def extract_seeds_dbscan(fat_prob, threshold=0.6, eps=3.0, min_samples=6,
                         max_points=60000, seed=0):
    """DBSCAN 으로 고확률 voxel 을 밀도 기반 군집화.

    연결요소가 큰 덩어리를 하나로 합치는 반면, DBSCAN 은 밀도가 끊기는 곳을
    경계로 잡아 더 잘게 나눈다. voxel 수가 많으면 무작위 subsample 한다.
    반환: (K,3) seed 좌표.
    """
    from sklearn.cluster import DBSCAN

    coords = np.argwhere(fat_prob >= threshold).astype(np.float64)
    if len(coords) == 0:
        return np.zeros((0, 3))
    if len(coords) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(coords), max_points, replace=False)
        coords = coords[idx]

    labels = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(coords)
    seeds = []
    for lab in np.unique(labels):
        if lab == -1:           # 잡음
            continue
        seeds.append(coords[labels == lab].mean(axis=0))
    return np.array(seeds) if seeds else np.zeros((0, 3))


def extract_seeds_poisson(fat_prob, threshold=0.45, min_dist=6.0,
                          max_seeds=4000, seed=0):
    """고확률 voxel 들을 최소거리 min_dist 로 고르게 뽑는 Poisson-disk 식 샘플링.

    연결요소 centroid 는 큰 덩어리당 점 1개만 줘서 seed 가 너무 적다. 마블링
    네트워크는 '많고 고르게 분포한' 시작점이 필요하므로, 확률이 높은 voxel
    들을 무작위 순서로 훑으며 이미 뽑힌 seed 와 min_dist 이상 떨어진 것만
    채택한다. 균일한 격자 occupancy 로 근접 검사를 O(1) 에 한다.
    반환: (K,3) seed 좌표.
    """
    coords = np.argwhere(fat_prob >= threshold).astype(np.float64)
    if len(coords) == 0:
        return np.zeros((0, 3))
    rng = np.random.default_rng(seed)
    rng.shuffle(coords)

    cell = min_dist / np.sqrt(3.0)            # 한 셀 안에는 seed 최대 1개
    grid = {}                                 # cell index -> seed 좌표
    accepted = []
    neigh = range(-1, 2)
    for c in coords:
        key = (int(c[0] // cell), int(c[1] // cell), int(c[2] // cell))
        ok = True
        for dz in neigh:
            for dy in neigh:
                for dx in neigh:
                    nk = (key[0] + dz, key[1] + dy, key[2] + dx)
                    p = grid.get(nk)
                    if p is not None and np.linalg.norm(p - c) < min_dist:
                        ok = False
                        break
                if not ok:
                    break
            if not ok:
                break
        if ok:
            grid[key] = c
            accepted.append(c)
            if len(accepted) >= max_seeds:
                break
    return np.array(accepted)


def thin_seeds(seeds, min_dist):
    """seed 들이 너무 촘촘하면 Voronoi 셀이 잘게 부서진다. 서로 min_dist 보다
    가까운 seed 는 하나만 남기는 greedy 솎아내기 (Poisson-disk 비슷한 효과)."""
    if len(seeds) == 0:
        return seeds
    kept = []
    for s in seeds:
        if all(np.linalg.norm(s - k) >= min_dist for k in kept):
            kept.append(s)
    return np.array(kept)
