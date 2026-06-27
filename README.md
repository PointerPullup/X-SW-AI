# 소고기 등심(loin) 마블링 3D 구조 생성 / Cellular Simulation 프로토타입

초안 PDF(전체 시스템 구조)와 클로드의견 PDF(알고리즘 선택)를 결합해, 확률
voxel 입력으로부터 **등심 스테이크 모양**의 3차원 마블링 네트워크를 생성하고,
**three.js 인터랙티브 3D 웹 뷰어**로 보여주는 시뮬레이션이다.

## 빠른 시작 (3D 뷰어 보기)

```bash
pip install numpy scipy matplotlib scikit-learn

python generate_testcase.py --out testcase.npz          # 등심 확률 voxel 생성
python visualize_testcase.py --testcase testcase.npz --out out/testcase_view.png  # 입력 미리보기
python simulate.py --testcase testcase.npz --out out    # 시뮬레이션 + 웹 export

# 3D 뷰어 실행 (file:// 직접 열기는 안 됨 → 로컬 서버 필요)
cd out/web
python -m http.server 8000
# 브라우저에서 http://localhost:8000 접속
```

뷰어 조작:
- 마우스 드래그=회전, 휠=줌
- **파이프라인 단계**: 알고리즘 순서대로(입력→seed→Voronoi→Worley→Ridged→L-System→최종)
  끊어서 3D로 확인. scalar 단계는 표시 임계값 슬라이더 제공.
- **단면 슬라이스**: X/Y/Z 축으로 잘라 내부 마블링 단면 보기.
- **결합조직 표시**: 기본색 / 대비강조(teal) / 숨김 토글.
- **지방 네트워크만 보기**, 복셀 크기 조절.
- **좌측 하단 창**: 마우스가 올라간 복셀이 근육/지방/결합조직 중 무엇인지 표시.

> 결합조직 voxel은 프로젝트 스펙(초안 §6-2, §7의 ECM/콜라겐)에 포함되어 유지하되,
> '확률 잡티'가 아니라 지방 줄기를 감싸는 **근주막(perimysium) 한 겹**으로 정의했다.
> 근육과 대비되는 색 + 강조/숨김 토글로 제어한다.

## 파일 구조

```
prototype/
├─ generate_testcase.py     # [요구사항 1] 확률 voxel 테스트케이스 생성 (+등심 마스크)
├─ simulate.py              # [요구사항 3] 전체 파이프라인 (입력→알고리즘→출력+웹export)
├─ marbling/                # [요구사항 2] 알고리즘을 따로따로 구현 + 주석
│  ├─ noise.py              #   Perlin/fBm, Ridged multifractal
│  ├─ worley.py             #   Worley(셀룰러) F2-F1, 비등방/계층
│  ├─ domain_warp.py        #   도메인 워핑, curl noise, 결 방향장
│  ├─ clustering.py         #   지방 seed 추출 (CC / DBSCAN / Poisson)
│  ├─ voronoi_partition.py  #   seed 기반 Voronoi 공간 분할
│  ├─ lsystem.py            #   L-System 확률적 분기 성장
│  ├─ compositing.py        #   smoothstep 합성·임계값 변조·채색
│  └─ steak_shape.py        #   등심 단면 슬랩 마스크 + 피하지방 캡
├─ web/index.html           # three.js 인터랙티브 3D 뷰어 (템플릿)
├─ testcase.npz             # 생성된 입력 (기본 56×260×320, 등심 슬랩)
└─ out/                     # 시뮬레이션 출력
   ├─ marbling_volume.npz   #   fat_prob/labels/seeds 볼륨
   ├─ *.png                 #   단면/투영 렌더
   └─ web/                  #   3D 뷰어 (index.html + labels/shade.bin.gz + meta.json)
```

## 실행

```bash
pip install numpy scipy matplotlib scikit-learn

# 1) 확률 voxel 테스트케이스 생성
python generate_testcase.py --nz 96 --ny 160 --nx 160 --fat-fraction 0.24 --out testcase.npz

# 2) 시뮬레이션 실행 (출력은 out/ 에)
python simulate.py --testcase testcase.npz --out out
```

빠른 검증용 작은 크기: `--nz 48 --ny 80 --nx 80`.

## 파이프라인 (초안 5절 구조 그대로)

```
[확률 voxel 테스트케이스]  (세그멘테이션 AI 출력 대체)
   → (1) Clustering           지방 seed 추출           clustering.py
   → (2) 결 방향장            curl noise + 전역 방향   domain_warp.py
   → (3) Voronoi 공간 분할    굵은 지방 줄기 경계      voronoi_partition.py
   → (4) 도메인 워핑 + Worley 미세 지방 그물망(F2-F1)  worley.py + domain_warp.py
   → (5) Ridged multifractal  가는 잔가지 텍스처       noise.py
   → (6) L-System 성장        지방 네트워크 골격       lsystem.py
   → (7) 합성+임계값변조+채색 최종 마블링 voxel        compositing.py
[3차원 마블링 구조 + 단면 렌더]
```

## 출력물 (out/)

- `marbling_volume.npz` : `fat_prob`(지방 확률 볼륨), `labels`(0근육/1지방/2결합조직), `seeds`
- `pipeline_stages.png` : 파이프라인 단계별 중간 결과 (z 중앙 슬라이스)
- `cross_sections.png`  : 사진 같은 채색 단면 6장 (여러 z)
- `mip_projections.png` : 3D 지방 네트워크 최대값 투영 (세 방향)

## 주요 손잡이(파라미터)

| 위치 | 파라미터 | 효과 |
|---|---|---|
| generate_testcase | `--fat-fraction` | 지방 비율 = 등급 (한우 상급↑) |
| simulate | `--aniso sz sy sx` | 비등방 거리. x<1 → 결 방향으로 길쭉 |
| compositing.threshold_to_fat | `fat_influence` | AI 확률이 마블링 밀도에 미치는 영향 |
| lsystem.grow_fat_network | `branch_prob`, `max_depth`, `start_radius` | 가지 밀도·깊이·두께 |
