"""
simulate.py
===========
요구사항 3: 테스트케이스를 입력으로, 알고리즘들을 조합해 시뮬레이션(출력) 생성.

초안 PDF 5절의 전체 시스템 구조를 그대로 따른다:

  [확률 voxel 테스트케이스]              <- generate_testcase.py (세그멘테이션 AI 대체)
        │
        ├─(1) Clustering  ──────────────> 지방 seed 추출            (clustering.py)
        │
        ├─(2) 결 방향장 ────────────────> curl noise + 전역 방향    (domain_warp.py)
        │
        ├─(3) Voronoi 공간 분할 ────────> 굵은 지방 줄기 경계       (voronoi_partition.py)
        │
        ├─(4) 도메인 워핑 + Worley ─────> 미세 지방 그물망(F2-F1)   (worley.py + domain_warp.py)
        │
        ├─(5) Ridged multifractal ─────> 가는 잔가지 텍스처         (noise.py)
        │
        ├─(6) L-System 성장 ───────────> 지방 네트워크 골격         (lsystem.py)
        │
        └─(7) 합성 + 임계값 변조 + 채색 > 최종 마블링 voxel         (compositing.py)
        │
  [3차원 마블링 구조 + 단면 렌더 출력]

사용:
    python simulate.py --testcase testcase.npz --out out
"""

import argparse
import os
import time
import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy import ndimage
from marbling import (
    clustering, voronoi_partition, worley, domain_warp, compositing, blobs,
)
from marbling.noise import make_perm, fbm3, ridged3, normalize01
from marbling.lsystem import grow_fat_network


def log(msg, t0):
    print(f"[{time.time() - t0:6.1f}s] {msg}", flush=True)


def run(testcase_path, out_dir, anisotropy=(1.0, 1.0, 0.5), seed=42):
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()

    # ----------------------------------------------------------------
    # 입력 로드: 확률 voxel 테스트케이스
    # ----------------------------------------------------------------
    d = np.load(testcase_path)
    shape = tuple(int(x) for x in d["shape"])
    p_fat = d["p_fat"].astype(np.float64)
    nz, ny, nx = shape
    # 등심 스테이크 마스크(있으면). 없으면 전체가 고기.
    mask = d["mask"] if "mask" in d.files else np.ones(shape, bool)
    edge_dist = d["edge_dist"] if "edge_dist" in d.files else None
    cap_weight = d["cap_weight"] if "cap_weight" in d.files else None
    log(f"loaded testcase {shape} ({np.prod(shape):,} voxels, "
        f"tissue {mask.mean()*100:.0f}%)", t0)

    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )

    # ----------------------------------------------------------------
    # (1) Clustering — 지방 seed 추출 (적게, 큰 영향반경)
    # ----------------------------------------------------------------
    # seed 마다 타원형 지방 '덩어리'를 만들 것이므로 seed 는 적고 듬성하게.
    # threshold 를 낮춰 seed 를 조직 전반에 더 고르게 분포 (마블링 분산).
    seeds = clustering.extract_seeds_poisson(
        p_fat, threshold=0.32, min_dist=7.0, seed=seed
    )
    log(f"(1) clustering -> {len(seeds)} fat seeds (분산 배치)", t0)

    # ----------------------------------------------------------------
    # (2) 결 방향장 — curl 약하게, 전역 결 강하게 (난류 X, 결 흐름 O)
    # ----------------------------------------------------------------
    grain = domain_warp.grain_direction_field(
        shape, seed=seed, base_dir=(0.10, 0.18, 1.0),
        curl_freq=0.018, curl_mix=0.28, stride=2,
    )
    log("(2) grain direction field (curl 약화)", t0)

    # ----------------------------------------------------------------
    # (2.5) seed 타원형 덩어리 — 마블링의 '주력' 패턴
    # ----------------------------------------------------------------
    seed_blob = blobs.seed_blob_field(
        shape, seeds, grain, r_along=6.5, r_perp=2.3, size_jitter=0.5,
        seed=seed)
    log(f"(2.5) seed 타원형 덩어리 생성 (max {seed_blob.max():.2f})", t0)

    # ----------------------------------------------------------------
    # (3) Voronoi — seed 영역(territory) 분할. 경계의 '일부만' 굵은 지방 seam.
    #     (피드백: Voronoi 는 영역 구분용. 모든 경계를 지방으로 쓰지 않는다)
    # ----------------------------------------------------------------
    vor = voronoi_partition.voronoi_fields(shape, seeds, anisotropy=anisotropy)
    boundary = vor["membrane"] > 0.55
    # 저주파 마스크로 경계의 일부 구간만 선택 → 가끔 나타나는 굵은 지방 seam
    sel = normalize01(fbm3(xx, yy, zz, make_perm(seed + 21),
                           octaves=2, base_freq=0.02)) > 0.5
    seam = ndimage.binary_dilation(boundary & sel, iterations=3)  # 두께 ~6 voxel
    voronoi_seam = normalize01(compositing.gaussian_blur3(
        seam.astype(float), sigma=2.0))
    log("(3) Voronoi territory seam (일부 경계만, 굵게+blur)", t0)

    # ----------------------------------------------------------------
    # (4) 도메인 워핑 + Worley — 보조 미세 텍스처 (약하게)
    # ----------------------------------------------------------------
    wz, wy, wx = domain_warp.warp_coordinates(
        zz, yy, xx, seed=seed, amplitude=7.0, freq=0.012, octaves=4
    )
    warped_coords = np.stack([wz.ravel(), wy.ravel(), wx.ravel()], axis=1)
    feat = worley.scatter_feature_points(shape, density=0.09, seed=seed + 5,
                                         jitter=0.95)
    f1, f2 = worley.worley_f1f2(warped_coords, feat, anisotropy=anisotropy)
    diff = (f2 - f1)
    worley_membrane = np.clip(
        1.0 - diff / (np.percentile(diff, 75) + 1e-9), 0.0, 1.0
    ).reshape(shape)
    log("(4) domain-warped Worley (보조 텍스처)", t0)

    # ----------------------------------------------------------------
    # (5) Ridged multifractal — 경계 불규칙성용 (저옥타브, 약하게)
    # ----------------------------------------------------------------
    perm_r = make_perm(seed + 333)
    ridged = ridged3(wz, wy, wx, perm_r, octaves=3, base_freq=0.05)
    log("(5) ridged (경계 변조용, 약화)", t0)

    # ----------------------------------------------------------------
    # (6) L-System — 덩어리를 잇는 가는 연결선 (결 따라, 좁은 각, 얕게)
    #     (피드백: 나뭇가지 방지 — 깊이/분기/각도 모두 낮춤)
    # ----------------------------------------------------------------
    branches = grow_fat_network(
        shape, seeds, grain, seed=seed,
        max_depth=2, steps_per_branch=18, step_len=1.6,
        start_radius=1.9, branch_prob=0.08, max_children=1,
        wander=0.22, branch_angle=0.35,
    )
    log(f"(6) L-System 연결선 (얕게/좁은각, max {branches.max():.2f})", t0)

    # ----------------------------------------------------------------
    # (7) 합성 (blob 주력) + 후처리 (blur → 임계 → closing → 작은조각 제거)
    # ----------------------------------------------------------------
    # 덩어리(blob)가 주력, 나머지는 보조. ridge/lsystem 비중을 낮춰 가지/균열 억제.
    fat_density = normalize01(
        0.40 * seed_blob
        + 0.14 * voronoi_seam
        + 0.16 * normalize01(worley_membrane)
        + 0.18 * branches
        + 0.06 * normalize01(ridged)
    )
    # 지역 변조: AI 확률(p_fat) 높은 곳 약하게 증폭 (솔리드 덩어리 방지, 완만한 편중)
    fat_density = fat_density * (0.8 + 0.35 * p_fat)
    # 비등방 blur: 결(x축) 방향으로 약하게 → 결 따라 이어짐 (덩어리 과합 방지)
    fat_density = normalize01(compositing.anisotropic_smooth(
        fat_density, sigma_along=1.5, sigma_perp=0.8, axis_along=2))

    # 피하지방 캡(흰 테두리)
    if edge_dist is not None and cap_weight is not None:
        rim = compositing.smoothstep(5.0, 0.0, edge_dist)
        fat_density = np.maximum(fat_density, rim * cap_weight)

    # 공간 가변 임계값: 외곽 낮게(지방↑)·중앙 높게(지방↓) + 저주파 변동 + AI 확률
    edge_norm = (normalize01(edge_dist) if edge_dist is not None
                 else np.zeros(shape))
    lowfreq = fbm3(zz, yy, xx, make_perm(seed + 9), octaves=3, base_freq=0.02)
    thresh = (0.52
              + 0.16 * (edge_norm - 0.4)     # 중앙 높임 / 외곽 낮춤
              + 0.06 * lowfreq               # 저주파 변동
              - 0.10 * (p_fat - 0.4))        # AI 확률 높은 곳 낮춤 (완만)

    fat_mask = (fat_density > thresh) & mask
    # 후처리: closing(끊긴 지방 잇기) → 작은 고립 조각 제거(잡티 정리)
    fat_mask = compositing.morphological_close(fat_mask, radius=1)
    fat_mask = compositing.remove_small_components(fat_mask, min_size=25)
    fat_mask = fat_mask & mask

    # 부드러운 density (마스크를 살짝 blur → 경계 그래픽 느낌 감소, colorize 용)
    fat_prob = compositing.gaussian_blur3(fat_mask.astype(float), sigma=0.8) * mask
    # 결합조직 = 지방을 감싸는 한 겹 막(근주막)
    labels = compositing.classify(fat_prob, fat_cut=0.5, shell=1)
    labels[~mask] = 255      # AIR
    log(f"(7) composited+후처리. fat={(labels==1).mean()*100:.1f}% "
        f"connective={(labels==2).mean()*100:.1f}% (of whole grid)", t0)

    # ----------------------------------------------------------------
    # 출력 저장
    # ----------------------------------------------------------------
    out_npz = os.path.join(out_dir, "marbling_volume.npz")
    np.savez_compressed(
        out_npz, shape=np.array(shape),
        fat_prob=fat_prob.astype(np.float32),
        labels=labels,
        seeds=seeds,
    )
    log(f"saved volume -> {out_npz}", t0)

    _render_outputs(out_dir, shape, p_fat, fat_prob, labels, branches,
                    worley_membrane, voronoi_seam, seed, t0)

    # 파이프라인 단계별 중간 볼륨(요구사항 1: 단계별로 끊어 보기). 알고리즘 순서대로.
    stages = {
        "input": p_fat * mask,
        "blob": seed_blob * mask,
        "voronoi": voronoi_seam * mask,
        "worley": normalize01(worley_membrane) * mask,
        "ridged": normalize01(ridged) * mask,
        "branches": branches * mask,
    }
    export_web(out_dir, shape, labels, fat_prob, stages, seeds, seed, t0)
    log("DONE.", t0)


def export_web(out_dir, shape, labels, fat_prob, stage_fields, seeds,
               seed, t0):
    """three.js 인터랙티브 뷰어가 읽을 voxel 데이터를 web/ 에 export.

    gzip 압축한 raw Uint8 바이너리로 저장한다:
      - labels.bin.gz        : 최종 라벨 (0근육 1지방 2결합 255공기), C-order
      - shade.bin.gz         : 근육 명암용 저주파 noise (0~255)
      - stage_<key>.bin.gz   : 파이프라인 단계별 중간 필드 (0~255 스칼라)
      - seeds.json           : 지방 seed 좌표 (단계 1 시각화용)
      - meta.json            : 차원/색/통계/단계목록
    브라우저는 매직바이트 확인 후 DecompressionStream 으로 풀어 복원한다.
    """
    import gzip
    import json

    web_dir = os.path.join(out_dir, "web")
    os.makedirs(web_dir, exist_ok=True)
    nz, ny, nx = shape

    def write_gz(name, arr_u8):
        with gzip.open(os.path.join(web_dir, name), "wb") as f:
            f.write(np.ascontiguousarray(arr_u8, dtype=np.uint8).tobytes())

    # 근육 명암용 저주파 3D noise (표면 voxel 색 변화)
    zz, yy, xx = np.meshgrid(
        np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij"
    )
    shade = normalize01(fbm3(zz, yy, xx, make_perm(seed + 77),
                             octaves=3, base_freq=0.05))
    write_gz("labels.bin.gz", labels)
    write_gz("shade.bin.gz", (shade * 255).astype(np.uint8))

    # 단계별 스칼라 필드 (0~255). 알고리즘 적용 순서대로.
    stage_names = {
        "input": "0. 입력 확률맵 (p_fat)",
        "blob": "2. Seed 타원형 덩어리 (주력)",
        "voronoi": "3. Voronoi 영역경계 seam",
        "worley": "4. Worley 보조 텍스처",
        "ridged": "5. Ridged 경계 변조",
        "branches": "6. L-System 연결선",
    }
    stages_meta = [
        {"key": "input", "name": stage_names["input"],
         "type": "scalar", "file": "stage_input.bin.gz"},
        {"key": "seeds", "name": "1. 지방 Seed 점", "type": "points"},
    ]
    write_gz("stage_input.bin.gz",
             (np.clip(stage_fields["input"], 0, 1) * 255).astype(np.uint8))
    for k in ["blob", "voronoi", "worley", "ridged", "branches"]:
        write_gz(f"stage_{k}.bin.gz",
                 (np.clip(stage_fields[k], 0, 1) * 255).astype(np.uint8))
        stages_meta.append({"key": k, "name": stage_names[k],
                            "type": "scalar", "file": f"stage_{k}.bin.gz"})
    stages_meta.append({"key": "final", "name": "7. 최종 마블링",
                        "type": "labels", "file": "labels.bin.gz"})

    # seed 좌표 (z,y,x) → 단계 1 시각화
    with open(os.path.join(web_dir, "seeds.json"), "w") as f:
        json.dump([[int(s[0]), int(s[1]), int(s[2])] for s in seeds], f)

    meta = {
        "nz": nz, "ny": ny, "nx": nx,
        "order": "C",   # index = (z*ny + y)*nx + x
        "labels": {"muscle": 0, "fat": 1, "connective": 2, "air": 255},
        "stages": stages_meta,
        "stats": {
            "fat_pct": float((labels == 1).mean() * 100),
            "connective_pct": float((labels == 2).mean() * 100),
            "muscle_pct": float((labels == 0).mean() * 100),
            "tissue_voxels": int((labels != 255).sum()),
            "n_seeds": int(len(seeds)),
        },
    }
    with open(os.path.join(web_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # 뷰어 템플릿(web/index.html)을 출력 폴더로 복사 → 데이터와 같은 위치.
    import shutil
    tpl = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                       "web", "index.html")
    if os.path.exists(tpl):
        shutil.copy(tpl, os.path.join(web_dir, "index.html"))

    log(f"exported web voxel data -> {web_dir} "
        f"(tissue {meta['stats']['tissue_voxels']:,} voxels)", t0)


def _render_outputs(out_dir, shape, p_fat, fat_prob, labels, branches,
                    worley_membrane, voronoi_membrane, seed, t0):
    """시뮬레이션 결과를 PNG 로 렌더. 단면 슬라이스 + 직교 투영 + 채색 단면."""
    nz, ny, nx = shape

    # --- 1) 파이프라인 단계별 중간 슬라이스 (z 중앙) ---
    zc = nz // 2
    stages = [
        ("input p_fat", p_fat[zc]),
        ("worley membrane", worley_membrane[zc]),
        ("voronoi membrane", voronoi_membrane[zc]),
        ("L-system branches", branches[zc]),
        ("final fat_prob", fat_prob[zc]),
        ("labels", labels[zc]),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    for ax, (title, img) in zip(axes.ravel(), stages):
        cmap = "viridis" if title != "labels" else "tab10"
        ax.imshow(img, cmap=cmap, origin="lower")
        ax.set_title(title)
        ax.axis("off")
    fig.suptitle(f"Marbling pipeline stages (z-slice {zc})", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "pipeline_stages.png"), dpi=110)
    plt.close(fig)
    log("rendered pipeline_stages.png", t0)

    # --- 2) 채색된 단면 (사진 같은 미리보기), 여러 z 슬라이스 ---
    perm_shade = make_perm(seed + 77)
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    zs = np.linspace(nz * 0.15, nz * 0.85, 6).astype(int)
    for ax, z in zip(axes.ravel(), zs):
        yy, xx = np.meshgrid(np.arange(ny), np.arange(nx), indexing="ij")
        shade = normalize01(fbm3(
            np.full_like(xx, z, dtype=float), yy, xx, perm_shade,
            octaves=3, base_freq=0.04))
        rgb = compositing.colorize_slice(fat_prob[z], shade, fat_cut=0.5)
        # 공기(마스크 밖)는 어두운 배경으로
        air = labels[z] == 255
        rgb[air] = 0.04
        ax.imshow(rgb, origin="lower")
        ax.set_title(f"z = {z}")
        ax.axis("off")
    fig.suptitle("Colorized marbling cross-sections", fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "cross_sections.png"), dpi=110)
    plt.close(fig)
    log("rendered cross_sections.png", t0)

    # --- 3) 평균 투영: 3D 지방 네트워크 밀도를 세 방향에서 본 모습 ---
    # (max 투영은 깊이가 깊으면 거의 다 포화되어버려, 밀도 표현엔 mean 이 낫다.
    #  밝을수록 그 시선 방향으로 지방이 많이 쌓여 있다는 뜻.)
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, axis, name in zip(axes, [0, 1, 2],
                              ["axial (Z)", "coronal (Y)", "sagittal (X)"]):
        proj = fat_prob.mean(axis=axis)
        ax.imshow(proj, cmap="magma", origin="lower")
        ax.set_title(f"mean projection {name}")
        ax.axis("off")
    fig.suptitle("Fat network - mean intensity projection (bright = fat-dense)",
                 fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "mip_projections.png"), dpi=110)
    plt.close(fig)
    log("rendered mip_projections.png", t0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testcase", default="testcase.npz")
    ap.add_argument("--out", default="out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--aniso", type=float, nargs=3, default=[1.0, 1.0, 0.5],
                    help="비등방 거리 스케일 (sz sy sx). x<1 이면 x 방향으로 길쭉.")
    args = ap.parse_args()
    run(args.testcase, args.out, anisotropy=tuple(args.aniso), seed=args.seed)


if __name__ == "__main__":
    main()
