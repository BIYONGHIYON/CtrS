# 92. 외부 모델에서 밴드별 밝기 보정과 관측 일치 사영의 효과 검증

| 분야 | 실험자 | 상태 | 판정 |
|:---:|:---:|:---:|:---:|
| 성능 개선 | 김경찬 · 이병현 | 평가 완료 | **성능 비교 아님** |

**변경**
ADWM, ARConv, CANNet, FusionNet, U2Net의 WV3 저자 가중치로 WV2에 전이했습니다. 모델별로 원본, 밴드별 밝기 보정만, 관측 일치 사영만, 두 보정 동시 적용을 비교했습니다. 네 조건에서 모델 가중치를 고정했으며 재학습하지 않았습니다.

**결과**
WV2 RR test 20장 평균에서 다섯 모델 모두 두 보정을 함께 적용했을 때 PSNR·SAM·ERGAS가 네 조건 중 가장 좋았습니다. 원본 대비 평균 PSNR은 1.75-3.08 dB, 밝기 보정 단독 대비 0.08-0.33 dB 향상됐습니다.

## 결과

각 칸은 PSNR(dB) / SAM(°) / ERGAS입니다. PSNR은 높을수록, SAM과 ERGAS는 낮을수록 좋습니다.

| 모델 | 원본 | 밝기 보정만 | 관측 일치 사영만 | 두 보정 모두 | 원본 대비 PSNR |
|---|---|---|---|---|---:|
| ADWM | 29.6009 / 5.8006 / 4.5894 | 31.2389 / 5.1915 / 3.7898 | 29.9877 / 5.5175 / 4.3820 | 31.4987 / 5.0635 / 3.6708 | +1.8978 |
| ARConv | 29.8534 / 5.4516 / 4.4176 | 31.9468 / 4.9214 / 3.4836 | 29.9878 / 5.3718 / 4.3539 | 32.0228 / 4.8867 / 3.4541 | +2.1694 |
| CANNet | 29.9564 / 5.4924 / 4.3475 | 31.8963 / 5.0024 / 3.5100 | 30.1511 / 5.3994 / 4.2503 | 31.9920 / 4.9614 / 3.4688 | +2.0356 |
| CANNet (공개 예측 실행) | 29.9583 / 5.4919 / 4.3465 | 31.8985 / 5.0021 / 3.5088 | 30.1530 / 5.3990 / 4.2493 | 31.9944 / 4.9611 / 3.4676 | +2.0360 |
| FusionNet | 27.0579 / 7.4858 / 6.0711 | 29.8118 / 5.7916 / 4.3945 | 28.1292 / 6.5669 / 5.3436 | 30.1414 / 5.6230 / 4.2291 | +3.0836 |
| U2Net | 30.4968 / 5.2585 / 4.0763 | 32.1580 / 4.8597 / 3.4152 | 30.9166 / 5.1568 / 3.9009 | 32.2461 / 4.8274 / 3.3807 | +1.7494 |
| *원본 SSA-MRN (참고 · 판정에 쓰지 않음)* | 28.5666 / 6.5219 / 5.0727 | 30.5112 / 5.6168 / 4.1126 | 29.1265 / 5.9126 / 4.7856 | 30.7965 / 5.3624 / 3.9761 | +2.2298 |

CANNet은 장면마다 k-means를 새로 돌려 실행마다 결과가 조금씩 달라집니다. 위 `CANNet` 행은 처음 평가한 실행이고, `CANNet (공개 예측 실행)` 행은 공개한 CANNet 예측 Release 네 개(보정 전·밝기 보정·관측 일치 사영·두 보정)를 모두 저장한 한 번의 실행입니다. 두 실행의 평균 PSNR 차이는 네 조건 모두 0.0024 dB 이하입니다. 공개 예측 실행의 보정 전 예측은 CANNet 평가 보고서의 Release(`predictions-benchmarks-cannet-author`, 저자 공식 테스트 코드)와 장면별 PSNR이 최대 0.0494 dB(장면 3) 다르고, 20장 중 13장이 0.001 dB를 넘습니다. 보정 효과를 장면 단위로 볼 때는 같은 실행의 보정 전 예측(`predictions-benchmarks-cannet-author-original`)과 비교합니다.

원본 SSA-MRN 행은 외부 모델과 같은 방식으로 두 보정을 붙여 본 참고 결과입니다. 가중치는 결과 비교 사이트와 같은 성능 54번 `C0_WV3_s42`이며, 원본 열은 사이트의 원본 SSA-MRN WV2 값과 소수 넷째 자리까지 같습니다. 연구 기준의 비교 기준(원본 SSA-MRN은 보정 없이 비교)은 바꾸지 않으며, 이 행은 판정에 쓰지 않습니다.

## 해석과 판정

다섯 모델에서 밝기 보정 단독이 PSNR 개선 폭의 대부분을 설명했습니다. 밝기 보정에 관측 일치 사영을 더했을 때 PSNR은 ADWM +0.2598, ARConv +0.0760, CANNet +0.0958, FusionNet +0.3296, U2Net +0.0882 dB 향상됐으며, 평균 SAM과 ERGAS도 모두 낮아졌습니다. 이 결과는 WV3 저자 가중치를 적용한 WV2 RR 20장에 한정됩니다. 다른 센서와 FR 조건의 효과는 이번 평가 범위 밖입니다. 참고로 원본 SSA-MRN에 같은 두 보정을 붙였을 때도 밝기 보정 대비 +0.2852 dB였으나, 이 값은 판정에 쓰지 않습니다.

<details>
<summary>방법</summary>

- 원본과 보정 조건은 모델별로 동일한 WV3 저자 가중치와 동일한 WV2 RR 장면 0-19를 사용했습니다.
- 입력을 2047로 정규화하고, 복원 결과를 원래 척도로 환산한 뒤 CtrS Python 평가기로 채점했습니다.
- 밝기 보정은 실험 82의 WV3 기준 통계와 WV2 입력 장면 통계를 사용했습니다. 모델 출력은 WV2의 원래 밝기 척도로 복귀시켰습니다.
- 관측 일치 사영은 실험 83의 K10 설정과 WV2 관측 연산자를 사용했습니다. 두 보정을 함께 적용할 때도 사영의 기준은 보정 전 WV2 MS입니다.
- ADWM·ARConv·FusionNet·U2Net은 Windows CPU, CANNet은 두 실행 모두 Kaggle Tesla T4 한 개에서 추론했습니다. 관측 일치 사영은 CPU에서 계산했습니다.
- 원본 SSA-MRN(참고)은 성능 54번 `C0_WV3_s42` 가중치를 다른 모델과 같은 보정·사영 경로(`evaluate.py --model ssa_mrn`)로 Windows CPU(AMD Ryzen 5 5600X)에서 계산했습니다.
- 수행: 김경찬이 다섯 모델의 네 조건 평가, CANNet 공개 예측 실행, 보정 예측 Release 15개를 맡았습니다. 이병현이 같은 실행의 CANNet 보정 전 예측 확인·공개와 원본 SSA-MRN 참고 결과를 맡았습니다.

</details>

<details>
<summary>재현 자료</summary>

장면별 결과와 평균은 다음 파일에 보관했습니다. 각 파일의 네 조건에 장면 0-19가 모두 들어 있는 것을 확인했습니다.

- [ADWM](results/adwm_wv2_ablation_20.json)
- [ARConv](results/arconv_wv2_ablation_20.json)
- [CANNet](results/cannet_wv2_ablation_20.json)
- [FusionNet](results/fusionnet_wv2_ablation_20.json)
- [U2Net](results/u2net_wv2_ablation_20.json)
- [CANNet (공개 예측 실행)](results/cannet_release_run_wv2_ablation_20.json)
- [원본 SSA-MRN (참고)](results/ssa_mrn_wv2_ablation_20.json)

WV2 예측 ZIP 16개(보정 예측 15개와 CANNet 공개 예측 실행의 보정 전 예측)는 아래 Release에 보관했습니다. 원본 SSA-MRN은 가중치가 저장소에 있어 CPU에서 재현되므로 예측 Release를 두지 않습니다.

<!-- wv2-calibration-prediction-releases -->

| 모델 | 보정 조건 | 예측 ZIP |
|---|---|---|
| ADWM | 밝기 보정 | [adwm_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-brightness/adwm_author-brightness_WV2_rr.zip) |
| ADWM | 관측 일치 사영 | [adwm_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-projection/adwm_author-projection_WV2_rr.zip) |
| ADWM | 두 보정 모두 | [adwm_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-both/adwm_author-both_WV2_rr.zip) |
| ARConv | 밝기 보정 | [arconv_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-brightness/arconv_author-brightness_WV2_rr.zip) |
| ARConv | 관측 일치 사영 | [arconv_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-projection/arconv_author-projection_WV2_rr.zip) |
| ARConv | 두 보정 모두 | [arconv_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-both/arconv_author-both_WV2_rr.zip) |
| CANNet | 보정 전 (보정 예측과 같은 실행) | [cannet_author-original_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-original/cannet_author-original_WV2_rr.zip) |
| CANNet | 밝기 보정 | [cannet_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-brightness/cannet_author-brightness_WV2_rr.zip) |
| CANNet | 관측 일치 사영 | [cannet_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-projection/cannet_author-projection_WV2_rr.zip) |
| CANNet | 두 보정 모두 | [cannet_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-both/cannet_author-both_WV2_rr.zip) |
| FusionNet | 밝기 보정 | [fusionnet_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-brightness/fusionnet_author-brightness_WV2_rr.zip) |
| FusionNet | 관측 일치 사영 | [fusionnet_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-projection/fusionnet_author-projection_WV2_rr.zip) |
| FusionNet | 두 보정 모두 | [fusionnet_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-both/fusionnet_author-both_WV2_rr.zip) |
| U2Net | 밝기 보정 | [u2net_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-brightness/u2net_author-brightness_WV2_rr.zip) |
| U2Net | 관측 일치 사영 | [u2net_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-projection/u2net_author-projection_WV2_rr.zip) |
| U2Net | 두 보정 모두 | [u2net_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-both/u2net_author-both_WV2_rr.zip) |

CANNet 예측 MAT 80개는 모두 재채점 검증을 통과했습니다. 기존 실험 92와 비교하면 네 조건의 평균 지표 12개가 소수 넷째 자리까지 일치하지 않았습니다. 기존 Release의 보정 전 예측과 비교했을 때 20장 중 13장이 PSNR 차이 기준인 0.001 dB를 넘었으며, 최대 차이는 장면 3의 0.049442652 dB였습니다.

입력 데이터와 가중치의 SHA-256은 기존 기록과 일치했습니다. 기존 Release는 저자 공식 테스트 코드(`run_test`), 이번 보정 예측은 CtrS 어댑터로 생성했습니다. 공식 코드로 다시 실행했을 때도 두 장이 기준을 넘었고, 기존 공식 코드 반복 실행에서도 차이가 있었습니다. k-means의 실행 간 변동은 가능한 원인이며, 정확한 원인은 확인되지 않았습니다.

CANNet 보정 전 예측은 보정 예측 3개와 같은 실행에서 `--save-predictions`가 함께 저장한 폴더를 다시 추론하지 않고 그대로 묶었습니다. 같은 폴더의 보정 예측 MAT 60개는 공개한 보정 Release 3개의 파일과 바이트 단위로 같았습니다. 보정 전 MAT 20개에는 장면 0-19가 모두 있고 NaN·Inf가 없으며, 재채점 평균이 그 실행의 결과 파일과 같았습니다.

</details>
