# 라이선스와 제3자 코드 안내

## 이 저장소의 라이선스

CtrS 팀이 작성한 코드와 문서는 [GNU GPL-3.0](LICENSE)을 따릅니다. 아래 제3자 코드·가중치·데이터에는 각 원 저작자의 조건이 적용되며, 이 저장소의 라이선스가 그 권리를 바꾸지 않습니다.

## SSA-MRN

- 원 논문: S. Xu, S. Zhong, H. Li, C. Gong, "Spectral–Spatial Attention-Guided Multi-Resolution Network for Pansharpening," *IEEE JSTARS*, vol. 18, pp. 7559–7571, 2025, [doi:10.1109/JSTARS.2025.3543827](https://doi.org/10.1109/JSTARS.2025.3543827) (CC BY 4.0).
- 공식 코드 [zhouchuanxu/SSA-MRN](https://github.com/zhouchuanxu/SSA-MRN)에는 라이선스가 명시되어 있지 않습니다. 그래서 공식 코드는 `SSA-MRN/references/upstream`에 고정 커밋 하위 모듈로만 연결하고, 사본을 저장소에 두지 않습니다.
- 실험 `provenance/`에 있던 공식 `network.py` 사본(수정본 포함)은 2026-12-09에 삭제했습니다. 원래 경로·크기·SHA-256과 출처는 각 폴더 `manifest.json`의 `removed_files`에 남겼습니다.
- SMOC와 실험 모델 코드에는 공식 `network.py`의 구조를 바탕으로 고친 부분이 있습니다. 그 바탕이 된 원 코드에 대한 권리는 원 저자에게 있으며, 이 저장소의 라이선스는 CtrS 팀이 작성한 부분에만 적용됩니다.

## 비교 모델

공식 코드는 모두 고정 커밋 하위 모듈(`SSA-MRN/benchmarks/<모델>/upstream`)로 연결하고 수정하지 않습니다.

| 모델 | 공식 코드 | 라이선스 | 저장소에 둔 것 |
|---|---|---|---|
| FusionNet | [liangjiandeng/DLPan-Toolbox](https://github.com/liangjiandeng/DLPan-Toolbox) | GPL-3.0 | 어댑터, 직접 학습한 가중치 |
| U2Net | [PSRben/U2Net](https://github.com/PSRben/U2Net) | GPL-3.0 | 어댑터, 직접 학습한 가중치, `provenance/`의 공식 소스 사본(라이선스 전문 동봉) |
| CANNet | [Duanyll/CANConv](https://github.com/Duanyll/CANConv) | GPL-3.0 | 어댑터 |
| ADWM | [Jie-1203/ADWM](https://github.com/Jie-1203/ADWM) | MIT | 어댑터, 직접 학습한 가중치 |
| ARConv | [Xueyangwang-will/ARConv](https://github.com/Xueyangwang-will/ARConv) | GPL-3.0 | 어댑터 |

- 저자 가중치는 가중치 자체의 재배포 조건이 확인된 경우에만 올립니다. U2Net 저자 WV3 가중치는 조건이 확인되지 않아 2026-12-09에 삭제했고, 파일 이름과 SHA-256만 `config.json`에 남겼습니다.

## 데이터

- PanCollection 데이터는 저장소에 넣지 않습니다. 출처: L.-J. Deng et al., "Machine Learning in Pansharpening: A Benchmark, from Shallow to Deep Networks," *IEEE GRSM*, 2022.
