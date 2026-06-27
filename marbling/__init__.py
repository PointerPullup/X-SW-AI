"""
marbling
========
AI 기반 소고기 근지방 3차원 구조 생성 / Cellular Simulation 알고리즘 모음.

각 알고리즘을 독립 모듈로 분리해 두었다 (요구사항 2: 따로따로 구현 + 주석):
  noise.py             : Perlin/fBm, Ridged multifractal
  worley.py            : Worley(셀룰러) 노이즈 / 보로노이 경계 (F2-F1)
  domain_warp.py       : 도메인 워핑, curl noise 흐름장, 결 방향장
  clustering.py        : 지방 seed 추출 (Connected Components / DBSCAN)
  voronoi_partition.py : seed 기반 Voronoi 공간 분할
  lsystem.py           : L-System 확률적 분기로 지방 네트워크 성장
  compositing.py       : smoothstep 합성·임계값 변조·채색
"""
