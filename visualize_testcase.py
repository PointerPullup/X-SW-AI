"""
visualize_testcase.py
=====================
요구사항 2: 테스트케이스(입력 확률 voxel)를 따로 볼 수 있게 시각화.

generate_testcase.py 가 만든 .npz 를 읽어, 시뮬레이션을 돌리기 전의 '입력'이
어떻게 생겼는지 PNG 로 보여준다. 세그멘테이션 AI 가 내놓을 확률맵에 해당한다.

사용:
    python visualize_testcase.py --testcase testcase.npz --out out/testcase_view.png
"""

import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# 한글 라벨 깨짐 방지 (Windows 기본 한글 폰트)
matplotlib.rcParams["font.family"] = "Malgun Gothic"
matplotlib.rcParams["axes.unicode_minus"] = False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testcase", default="testcase.npz")
    ap.add_argument("--out", default="out/testcase_view.png")
    args = ap.parse_args()

    import os
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    d = np.load(args.testcase)
    shape = tuple(int(x) for x in d["shape"])
    nz, ny, nx = shape
    p_fat = d["p_fat"].astype(float)
    p_muscle = d["p_muscle"].astype(float)
    p_conn = d["p_connective"].astype(float)
    has_mask = "mask" in d.files
    mask = d["mask"] if has_mask else np.ones(shape, bool)
    zc = nz // 2

    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    # 1행: z 중앙 단면의 세 확률
    for ax, (title, vol, cmap) in zip(
        axes[0],
        [("p_fat (지방 확률)", p_fat, "inferno"),
         ("p_muscle (근육 확률)", p_muscle, "Reds"),
         ("p_connective (결합조직 확률)", p_conn, "Blues")],
    ):
        im = ax.imshow(vol[zc], cmap=cmap, origin="lower", vmin=0, vmax=1)
        ax.set_title(title)
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.04)

    # 2행: 등심 마스크 / p_fat 평균투영(3D 분포) / p_fat 히스토그램
    axes[1, 0].imshow(mask[zc], cmap="gray", origin="lower")
    axes[1, 0].set_title(f"steak mask (tissue {mask.mean()*100:.0f}%)")
    axes[1, 0].axis("off")

    proj = p_fat.mean(axis=0)
    im = axes[1, 1].imshow(proj, cmap="inferno", origin="lower")
    axes[1, 1].set_title("p_fat mean projection (Z축 적분)")
    axes[1, 1].axis("off")
    fig.colorbar(im, ax=axes[1, 1], fraction=0.04)

    tissue_fat = p_fat[mask]
    axes[1, 2].hist(tissue_fat.ravel(), bins=50, color="#d96a5b")
    axes[1, 2].set_title("p_fat 분포 (조직 내부)")
    axes[1, 2].set_xlabel("지방 확률"); axes[1, 2].set_ylabel("voxel 수")

    fig.suptitle(
        f"Test case (input probability voxels)  -  {nx}x{ny}x{nz} = "
        f"{np.prod(shape):,} voxels", fontsize=14)
    fig.tight_layout()
    fig.savefig(args.out, dpi=110)
    print(f"[testcase-view] saved -> {args.out}")
    print(f"  p_fat mean(tissue)={tissue_fat.mean():.3f}  "
          f">0.5 = {(tissue_fat>0.5).mean()*100:.1f}%")


if __name__ == "__main__":
    main()
