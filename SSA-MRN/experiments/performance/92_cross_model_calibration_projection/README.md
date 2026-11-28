# 92. 외부 모델에서 밴드별 밝기 보정과 관측 일치 사영의 효과 검증

| 분야 | 실험자 | 상태 | 판정 |
|:---:|:---:|:---:|:---:|
| 성능 개선 | 김경찬 | 평가 완료 | **성능 비교 아님** |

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
| FusionNet | 27.0579 / 7.4858 / 6.0711 | 29.8118 / 5.7916 / 4.3945 | 28.1292 / 6.5669 / 5.3436 | 30.1414 / 5.6230 / 4.2291 | +3.0836 |
| U2Net | 30.4968 / 5.2585 / 4.0763 | 32.1580 / 4.8597 / 3.4152 | 30.9166 / 5.1568 / 3.9009 | 32.2461 / 4.8274 / 3.3807 | +1.7494 |

## 해석과 판정

다섯 모델에서 밝기 보정 단독이 PSNR 개선 폭의 대부분을 설명했습니다. 밝기 보정에 관측 일치 사영을 더했을 때 PSNR은 ADWM +0.2598, ARConv +0.0760, CANNet +0.0958, FusionNet +0.3296, U2Net +0.0882 dB 향상됐으며, 평균 SAM과 ERGAS도 모두 낮아졌습니다. 이 결과는 WV3 저자 가중치를 적용한 WV2 RR 20장에 한정됩니다. 다른 센서와 FR 조건의 효과는 이번 평가 범위 밖입니다.

<details>
<summary>방법</summary>

- 원본과 보정 조건은 모델별로 동일한 WV3 저자 가중치와 동일한 WV2 RR 장면 0-19를 사용했습니다.
- 입력을 2047로 정규화하고, 복원 결과를 원래 척도로 환산한 뒤 CtrS Python 평가기로 채점했습니다.
- 밝기 보정은 실험 82의 WV3 기준 통계와 WV2 입력 장면 통계를 사용했습니다. 모델 출력은 WV2의 원래 밝기 척도로 복귀시켰습니다.
- 관측 일치 사영은 실험 83의 K10 설정과 WV2 관측 연산자를 사용했습니다. 두 보정을 함께 적용할 때도 사영의 기준은 보정 전 WV2 MS입니다.
- ADWM·ARConv·FusionNet·U2Net은 Windows CPU, CANNet은 Kaggle Tesla T4 한 개에서 추론했습니다. 관측 일치 사영은 CPU에서 계산했습니다.

</details>

<details>
<summary>재현 자료</summary>

장면별 결과와 평균은 다음 파일에 보관했습니다. 각 파일의 네 조건에 장면 0-19가 모두 들어 있는 것을 확인했습니다.

- [ADWM](results/adwm_wv2_ablation_20.json)
- [ARConv](results/arconv_wv2_ablation_20.json)
- [CANNet](results/cannet_wv2_ablation_20.json)
- [FusionNet](results/fusionnet_wv2_ablation_20.json)
- [U2Net](results/u2net_wv2_ablation_20.json)

WV2 보정 예측 ZIP 15개는 아래 Release에 보관했습니다.

<!-- wv2-calibration-prediction-releases -->

| Model | Condition | Asset |
|---|---|---|
| adwm | brightness | [adwm_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-brightness/adwm_author-brightness_WV2_rr.zip) |
| adwm | projection | [adwm_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-projection/adwm_author-projection_WV2_rr.zip) |
| adwm | both | [adwm_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-both/adwm_author-both_WV2_rr.zip) |
| arconv | brightness | [arconv_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-brightness/arconv_author-brightness_WV2_rr.zip) |
| arconv | projection | [arconv_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-projection/arconv_author-projection_WV2_rr.zip) |
| arconv | both | [arconv_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-both/arconv_author-both_WV2_rr.zip) |
| cannet | brightness | [cannet_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-brightness/cannet_author-brightness_WV2_rr.zip) |
| cannet | projection | [cannet_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-projection/cannet_author-projection_WV2_rr.zip) |
| cannet | both | [cannet_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-both/cannet_author-both_WV2_rr.zip) |
| fusionnet | brightness | [fusionnet_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-brightness/fusionnet_author-brightness_WV2_rr.zip) |
| fusionnet | projection | [fusionnet_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-projection/fusionnet_author-projection_WV2_rr.zip) |
| fusionnet | both | [fusionnet_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-both/fusionnet_author-both_WV2_rr.zip) |
| u2net | brightness | [u2net_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-brightness/u2net_author-brightness_WV2_rr.zip) |
| u2net | projection | [u2net_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-projection/u2net_author-projection_WV2_rr.zip) |
| u2net | both | [u2net_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-both/u2net_author-both_WV2_rr.zip) |

CANNet validation exception: all 80 saved MAT predictions passed rescoring. All 12 means differed from the archived experiment at four decimal places. Against the existing author Release, 13/20 original scenes exceeded 0.001 dB; maximum 0.049442652 dB (scene 3). Input and weights SHA-256 matched. The historical Release used upstream run_test; this run used the CtrS adapter. An upstream rerun still exceeded the threshold on two scenes, and historical upstream repeats also varied. K-means variability is a possible contributor; the precise cause of the discrepancies was not isolated.

</details>
