"""
generate_testcase.py
====================
요구사항 1: 확률 voxel 테스트케이스 생성.

실제 파이프라인에서는 '소고기 단면 이미지 → 세그멘테이션 AI → 근육/지방/결합
조직 확률맵 → 3D voxel 확률 볼륨' 순서로 입력이 만들어진다(초안 5절, 6-1/6-2).
세그멘테이션 AI 와 실제 이미지는 아직 없으므로, 그 AI 의 '출력에 해당하는'
3차원 확률 voxel 을 합성해서 테스트케이스로 쓴다.

각 voxel 은 3개 확률을 가진다 (초안 6-2):
  - p_muscle     : 근육세포일 확률
  - p_fat        : 지방세포일 확률
  - p_connective : 결합조직일 확률
세 확률의 합은 1.

지방 확률은 그냥 random 이 아니라, 실제 마블링처럼 '저주파로 뭉친 + 결 방향성
있는' 분포가 되도록 fBm + 비등방 워핑으로 만든다. 이러면 뒤단의 clustering
이 의미 있는 seed 를 뽑을 수 있다.

사용:
    python generate_testcase.py --nz 96 --ny 160 --nx 160 --out testcase.npz
"""

import argparse
import os
import numpy as np

from marbling.noise import fbm3, make_perm, normalize01


def generate(shape, seed=20260626, fat_fraction=0.22):
    """shape=(nz,ny,nx) 확률 voxel 테스트케이스를 만든다.

    fat_fraction: 대략적인 지방 voxel 비율 목표 (등급 손잡이). 한우 상급일수록
                  크게. 임계값을 이 비율에 맞춰 자동 조정한다.
    반환 dict: p_muscle, p_fat, p_connective (각 shape 배열).
    """
    nz, ny, nx = shape
    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )

    # --- 비등방 좌표: x 방향을 늘려(주파수 낮춰) 결 방향으로 길쭉한 패턴 ---
    sx, sy, sz = 0.45, 1.0, 1.0    # x 축 패턴을 길게
    p_low = make_perm(seed)
    p_mid = make_perm(seed + 101)

    # 저주파 fBm: 굵은 지방 군집의 위치를 정함
    coarse = fbm3(xx * sx, yy * sy, zz * sz, p_low,
                  octaves=4, base_freq=0.018)
    # 중간주파 fBm: 군집 안의 변화
    mid = fbm3(xx * sx, yy * sy, zz * sz, p_mid,
               octaves=5, base_freq=0.05)

    field = normalize01(0.7 * coarse + 0.3 * mid)

    # --- 목표 지방 비율에 맞춰 확률로 변환 ---
    # field 상위 fat_fraction 분위수를 기준점으로 잡고 부드럽게 매핑.
    cut = np.quantile(field, 1.0 - fat_fraction)
    spread = 0.12
    p_fat = 1.0 / (1.0 + np.exp(-(field - cut) / spread))   # 로지스틱

    # 결합조직: 지방 군집 '가장자리'에서 높게 (지방과 근육 사이 띠)
    edge = np.abs(field - cut)
    p_conn = np.exp(-(edge ** 2) / (2 * 0.05 ** 2)) * 0.5
    p_conn = np.clip(p_conn, 0, 1) * (1 - p_fat)

    p_muscle = np.clip(1.0 - p_fat - p_conn, 0.0, 1.0)

    # 정규화 (합 = 1)
    s = p_muscle + p_fat + p_conn + 1e-9
    return {
        "p_muscle": (p_muscle / s).astype(np.float32),
        "p_fat": (p_fat / s).astype(np.float32),
        "p_connective": (p_conn / s).astype(np.float32),
    }


def main():
    # 기본값을 등심 슬랩 형태(넓고 얇게)로, 해상도도 크게 키운다.
    # z=두께(얇음), x=등심 긴 방향(결), y=짧은 방향.
    ap = argparse.ArgumentParser()
    ap.add_argument("--nz", type=int, default=56)
    ap.add_argument("--ny", type=int, default=260)
    ap.add_argument("--nx", type=int, default=320)
    ap.add_argument("--fat-fraction", type=float, default=0.24,
                    help="지방 비율 = 등급. 등심 상급일수록 크게.")
    ap.add_argument("--seed", type=int, default=20260626)
    ap.add_argument("--steak", action="store_true", default=True,
                    help="등심 단면 모양 마스크 적용 (기본 on)")
    ap.add_argument("--no-steak", dest="steak", action="store_false")
    ap.add_argument("--out", default="testcase.npz")
    args = ap.parse_args()

    shape = (args.nz, args.ny, args.nx)
    print(f"[testcase] generating probabilistic voxel grid {shape} "
          f"({np.prod(shape):,} voxels) ...")
    data = generate(shape, seed=args.seed, fat_fraction=args.fat_fraction)

    extra = {}
    if args.steak:
        from marbling.steak_shape import loin_slab_mask
        sm = loin_slab_mask(shape, seed=args.seed)
        mask = sm["mask"]
        # 공기(air) 영역의 확률은 0 으로. 마스크/캡 정보도 함께 저장.
        for k in ("p_muscle", "p_fat", "p_connective"):
            data[k] = (data[k] * mask).astype(np.float32)
        extra = {
            "mask": mask,
            "edge_dist": sm["edge_dist"],
            "cap_weight": sm["cap_weight"],
        }
        print(f"[testcase] loin steak mask applied "
              f"(tissue voxels = {mask.sum():,} / {mask.size:,} = "
              f"{mask.mean() * 100:.1f}%)")

    np.savez_compressed(args.out, shape=np.array(shape), **data, **extra)
    fat = data["p_fat"]
    print(f"[testcase] saved -> {os.path.abspath(args.out)}")
    print(f"[testcase] p_fat   mean={fat.mean():.3f} "
          f"(>0.5 voxels = {(fat > 0.5).mean() * 100:.1f}%)")
    print(f"[testcase] p_muscle mean={data['p_muscle'].mean():.3f}")
    print(f"[testcase] p_conn   mean={data['p_connective'].mean():.3f}")


if __name__ == "__main__":
    main()
