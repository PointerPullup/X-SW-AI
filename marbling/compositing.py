"""
compositing.py
==============
합성·채색 (클로드의견 PDF '합성·채색' 절).

여러 field 를 하나의 최종 지방 density 로 합치고, 지방/근육으로 가른 뒤
색을 입힌다. 핵심 아이디어:
  - 단순 임계값(hard threshold) 대신 smoothstep 으로 부드럽게 자른다.
  - 임계값 자체를 저주파 fBm 으로 흔들어 지방 줄기 두께를 들쭉날쭉하게.
  - 채색: 근육 베이스(저주파 명암 변화) + 크림빛 지방 + 경계 글로우(SSS 느낌).
"""

import numpy as np
from .noise import fbm3, make_perm, normalize01


def smoothstep(edge0, edge1, x):
    """[edge0, edge1] 구간을 0→1 로 부드럽게 보간 (Hermite). 임계 부근의
    계단 현상을 없애 지방/근육 경계를 매끄럽게 만든다."""
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-9), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def combine_fields(worley_membrane, voronoi_membrane, branches, ridged,
                   weights=(0.9, 0.7, 1.0, 0.35)):
    """4개 field 를 가중 합성해 raw 지방 density 를 만든다.

      - worley_membrane  : 미세 그물망 (다발 사이 막)
      - voronoi_membrane : seed 기반 굵은 지방 줄기 경계
      - branches         : L-System 가지 골격
      - ridged           : 가는 능선 잔가지 텍스처
    반환: [0,1] 정규화된 raw density.
    """
    w = weights
    raw = (w[0] * worley_membrane + w[1] * voronoi_membrane
           + w[2] * branches + w[3] * ridged)
    return normalize01(raw)


def threshold_to_fat(raw_density, shape, seed, base_thresh=0.5,
                     thresh_jitter=0.12, softness=0.12,
                     fat_field=None, fat_influence=0.35):
    """smoothstep + fBm 임계값 변조로 raw density → 지방 확률[0,1].

    핵심 아이디어: 지방을 '솔리드로 채우지' 않고 항상 네트워크(능선) 구조로
    유지하되, 임계값(thresh)을 위치마다 흔들어 줄기 두께/밀도를 조절한다.
      - fBm 으로 임계값을 ±thresh_jitter 흔들어 → 줄기 두께가 들쭉날쭉.
      - 입력 fat_field(AI 확률) 가 높은 곳은 임계값을 낮춰 → 그 구역에서
        네트워크가 더 촘촘/굵게 (마블링이 더 발달). 낮은 곳은 임계값을
        높여 → 줄기가 가늘어지고 끊긴다.
    이렇게 하면 'AI 가 본 지방 분포'를 존중하면서도 솔리드 덩어리가 아니라
    실제 같은 가지형 네트워크가 나온다.
    """
    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    perm = make_perm(seed + 9001)
    jitter = fbm3(zz, yy, xx, perm, octaves=3, base_freq=0.02)  # [-1,1]
    thresh = base_thresh + thresh_jitter * jitter
    if fat_field is not None:
        # fat_field 0.5 기준으로 임계값을 ∓fat_influence 만큼 이동.
        thresh = thresh - fat_influence * (fat_field - 0.5) * 2.0
    fat = smoothstep(thresh - softness, thresh + softness, raw_density)
    return fat


def gaussian_blur3(vol, sigma=1.5):
    """3D Gaussian blur. 날카로운 복셀 경계를 부드럽게 → 그래픽 느낌 감소.
    합성된 density 에 적용해 경계를 매끄럽게 만든다."""
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(vol, sigma=sigma)


def anisotropic_smooth(vol, sigma_along=2.4, sigma_perp=0.8, axis_along=2):
    """비등방 blur: 결 방향(axis_along)으로 더 강하게 흐릿하게 → 지방이 결을
    따라 이어지는 느낌. (축 정렬 근사: 전역 결이 x축이라 가정.)"""
    from scipy.ndimage import gaussian_filter
    sig = [sigma_perp, sigma_perp, sigma_perp]
    sig[axis_along] = sigma_along
    return gaussian_filter(vol, sigma=sig)


def morphological_close(mask, radius=2):
    """이진 마스크 closing(팽창 후 침식). 가까이 끊긴 지방을 자연스럽게 잇는다."""
    from scipy import ndimage
    st = ndimage.generate_binary_structure(3, 1)
    m = ndimage.binary_dilation(mask, st, iterations=radius)
    m = ndimage.binary_erosion(m, st, iterations=radius)
    return m


def remove_small_components(mask, min_size=40):
    """작은 고립 덩어리(잡티) 제거 → 표면에 흩뿌린 흰 점 정리."""
    from scipy import ndimage
    structure = np.ones((3, 3, 3), dtype=int)
    labels, n = ndimage.label(mask, structure=structure)
    if n == 0:
        return mask
    sizes = ndimage.sum(np.ones_like(mask), labels, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, dtype=bool)
    keep[1:] = sizes >= min_size
    return keep[labels]


def classify(fat_prob, fat_cut=0.5, shell=1):
    """지방 확률 볼륨을 3-클래스 라벨로 분류 (초안의 voxel 3-확률 대응).
      0 = 근육(muscle), 1 = 지방(fat), 2 = 결합조직(connective, 근주막 막)

    결합조직을 '확률 띠'로 잡으면 근육 전체에 잡티처럼 흩어져 얼룩져 보인다.
    실제로 결합조직(근주막, perimysium)은 지방 줄기를 '감싸는 얇은 막'이다.
    그래서 지방 영역을 shell voxel 만큼 팽창(dilation)시킨 뒤 지방을 뺀
    '외곽 한 겹'을 결합조직으로 정의한다 → 깔끔한 막 구조 + 비잡티.
    """
    from scipy import ndimage
    labels = np.zeros(fat_prob.shape, dtype=np.uint8)
    fat = fat_prob >= fat_cut
    labels[fat] = 1
    if shell > 0 and fat.any():
        # 결합조직 = 지방 줄기를 감싸는 한 겹 막(근주막, perimysium).
        # 지방 경계를 shell voxel 만큼 팽창 후 지방을 뺀 외곽 껍데기.
        # (확률 띠 방식의 '근육 속 잡티'와 달리 지방에 붙은 깔끔한 막)
        ring = ndimage.binary_dilation(fat, iterations=shell) & ~fat
        labels[ring] = 2
    return labels


def colorize_slice(fat_prob, muscle_shade, fat_cut=0.5):
    """2D 슬라이스(fat_prob) 를 RGB 로 채색. 사진 같은 단면 미리보기용.

      - 근육: 진한 적색 베이스 + muscle_shade(저주파 noise) 로 미묘한 명암.
      - 지방: 크림빛 흰색.
      - 경계: 살짝 밝은 번짐(서브서피스 느낌) — 지방 가장자리를 밝게.
    입력 fat_prob, muscle_shade 는 같은 2D shape. 반환: (H,W,3) [0,1].
    """
    h, w = fat_prob.shape
    img = np.zeros((h, w, 3))

    # 근육 베이스 색 (적색 계열) + shade 변조
    shade = 0.85 + 0.3 * (muscle_shade - 0.5)
    muscle = np.stack([
        0.55 * shade, 0.13 * shade, 0.14 * shade
    ], axis=-1)

    # 지방 색 (크림빛)
    fat = np.array([0.96, 0.93, 0.86])

    t = smoothstep(fat_cut - 0.08, fat_cut + 0.08, fat_prob)[..., None]
    img = muscle * (1 - t) + fat * t

    # 경계 글로우: 지방 확률이 cut 근처인 곳을 밝게 더한다.
    glow = np.exp(-((fat_prob - fat_cut) ** 2) / (2 * 0.04 ** 2))
    img += glow[..., None] * 0.12
    return np.clip(img, 0.0, 1.0)
