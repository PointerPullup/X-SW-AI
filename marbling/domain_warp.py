"""
domain_warp.py
==============
도메인 워핑(Domain warping) + 컬 노이즈(curl noise) 흐름장.

격자에서 나온 보로노이/Worley 는 너무 기계적이라 그대로 쓰면 인공적이다.
클로드의견 PDF 가 '사실상 필수'라고 한 단계: 좌표 자체를 fBm 으로 휘게 한 뒤
샘플링하면 마블링 특유의 출렁이는 곡선이 나온다. 여기에 전역 결 방향을
주는 curl noise 흐름장을 섞어 지방 줄기가 한쪽으로 흐르게 만든다.
"""

import numpy as np
from .noise import fbm3, make_perm


def warp_coordinates(zz, yy, xx, seed, amplitude=8.0, freq=0.012, octaves=4):
    """좌표 (zz,yy,xx) 를 fBm 벡터장으로 휘게 만든다.

    서로 다른 seed 의 fBm 3개를 z/y/x 변위로 써서 좌표마다 다른 방향으로
    밀어준다. amplitude 가 클수록 더 크게 출렁인다.
    반환: 워핑된 (wz, wy, wx).
    """
    p1 = make_perm(seed + 1)
    p2 = make_perm(seed + 2)
    p3 = make_perm(seed + 3)
    dz = fbm3(zz, yy, xx, p1, octaves=octaves, base_freq=freq)
    dy = fbm3(zz, yy, xx, p2, octaves=octaves, base_freq=freq)
    dx = fbm3(zz, yy, xx, p3, octaves=octaves, base_freq=freq)
    return zz + dz * amplitude, yy + dy * amplitude, xx + dx * amplitude


def curl_noise_field(zz, yy, xx, seed, freq=0.02, eps=1.0):
    """3D curl noise 흐름장. 발산이 0(divergence-free)인 부드러운 벡터장으로,
    소용돌이치며 끊김 없이 흐르는 결을 만든다.

    원리: 벡터 포텐셜 P=(P1,P2,P3) 의 회전(curl)을 쓰면 발산이 0 이 된다.
        v = ∇ × P
    각 포텐셜 성분은 서로 다른 seed 의 fBm 으로 만든다. 유한차분으로 편미분.
    반환: 단위벡터화된 (vz, vy, vx) 흐름장.
    """
    pa = make_perm(seed + 11)
    pb = make_perm(seed + 22)
    pc = make_perm(seed + 33)

    def P1(z, y, x): return fbm3(z, y, x, pa, octaves=3, base_freq=freq)
    def P2(z, y, x): return fbm3(z, y, x, pb, octaves=3, base_freq=freq)
    def P3(z, y, x): return fbm3(z, y, x, pc, octaves=3, base_freq=freq)

    # 편미분 (중심 차분)
    def d(f, axis):
        if axis == 0:
            return (f(zz + eps, yy, xx) - f(zz - eps, yy, xx)) / (2 * eps)
        if axis == 1:
            return (f(zz, yy + eps, xx) - f(zz, yy - eps, xx)) / (2 * eps)
        return (f(zz, yy, xx + eps) - f(zz, yy, xx - eps)) / (2 * eps)

    # curl 의 각 성분
    vz = d(P3, 1) - d(P2, 2)
    vy = d(P1, 2) - d(P3, 0)
    vx = d(P2, 0) - d(P1, 1)

    mag = np.sqrt(vz * vz + vy * vy + vx * vx) + 1e-9
    return vz / mag, vy / mag, vx / mag


def grain_direction_field(shape, seed, base_dir=(0.0, 0.2, 1.0),
                          curl_freq=0.02, curl_mix=0.5, stride=1):
    """근육 결(grain) 방향장: 전역 기본 방향 + curl noise 를 섞는다.

    base_dir 로 '근섬유가 대체로 향하는 방향'을 주고(초안의 근육 방향성),
    curl noise 로 국소적인 출렁임을 더한다. L-System 가지 성장의 진행
    방향으로 쓰인다.

    stride>1: curl noise 는 저주파라 거친 격자에서 계산한 뒤 trilinear
    업샘플해도 결과가 거의 같다. 큰 grid 에서 연산량을 stride^3 배 줄인다.
    반환: (vz,vy,vx) 각 shape 형태, 단위벡터.
    """
    nz, ny, nx = shape
    if stride > 1:
        # 거친 격자에서 curl noise 계산 (실좌표는 stride 배 간격)
        cz_, cy_, cx_ = (np.arange(0, nz, stride),
                         np.arange(0, ny, stride),
                         np.arange(0, nx, stride))
        gz, gy, gx = np.meshgrid(cz_, cy_, cx_, indexing="ij")
        vz, vy, vx = curl_noise_field(gz, gy, gx, seed, freq=curl_freq)
        # 원 해상도로 업샘플
        from scipy.ndimage import zoom
        factors = (nz / vz.shape[0], ny / vz.shape[1], nx / vz.shape[2])
        vz = zoom(vz, factors, order=1)
        vy = zoom(vy, factors, order=1)
        vx = zoom(vx, factors, order=1)
        # 크기 정확히 맞추기 (zoom 반올림 보정)
        vz, vy, vx = (a[:nz, :ny, :nx] for a in (vz, vy, vx))
    else:
        zz, yy, xx = np.meshgrid(
            np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
        )
        vz, vy, vx = curl_noise_field(zz, yy, xx, seed, freq=curl_freq)

    b = np.asarray(base_dir, dtype=np.float64)
    b = b / (np.linalg.norm(b) + 1e-9)
    vz = (1 - curl_mix) * b[0] + curl_mix * vz
    vy = (1 - curl_mix) * b[1] + curl_mix * vy
    vx = (1 - curl_mix) * b[2] + curl_mix * vx
    mag = np.sqrt(vz * vz + vy * vy + vx * vx) + 1e-9
    return vz / mag, vy / mag, vx / mag
