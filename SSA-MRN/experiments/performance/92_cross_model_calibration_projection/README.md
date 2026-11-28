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

기존 저자 가중치를 재사용했으며, 이번 실험에서 생성한 체크포인트와 Release 자산은 없습니다.

<!-- wv2-calibration-prediction-releases -->

| Release | Asset | SHA-256 |
|---|---|---|
| `predictions-benchmarks-adwm-author-brightness` | [adwm_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-brightness/adwm_author-brightness_WV2_rr.zip) | `79bb22761b998ebfd69e0fe1af6485cb0ce6b080d6020a733bd3ba0974563cfe` |
| `predictions-benchmarks-adwm-author-projection` | [adwm_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-projection/adwm_author-projection_WV2_rr.zip) | `f08f4430f1b685d4060fc7eef6f316e10b2dca04e99322952e619f6bd76503c2` |
| `predictions-benchmarks-adwm-author-both` | [adwm_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-adwm-author-both/adwm_author-both_WV2_rr.zip) | `12934e88344333710040423893276f2569225b8cddaa9b789cd4756c779a125d` |
| `predictions-benchmarks-arconv-author-brightness` | [arconv_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-brightness/arconv_author-brightness_WV2_rr.zip) | `8f1d470bc3f9e080fdb4859605794f5fa9d210042aede583fe4a1ee9cd684495` |
| `predictions-benchmarks-arconv-author-projection` | [arconv_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-projection/arconv_author-projection_WV2_rr.zip) | `8ea559b37db0a1d2caa43a991b4e5f90f9c9e2518c894b4e456bd38d89e2128f` |
| `predictions-benchmarks-arconv-author-both` | [arconv_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-arconv-author-both/arconv_author-both_WV2_rr.zip) | `9f9a2c1e10a991f93bf4d9fdca294c36640d34953750d72feb71d090bd14daed` |
| `predictions-benchmarks-cannet-author-brightness` | [cannet_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-brightness/cannet_author-brightness_WV2_rr.zip) | `4d10d8208af5aab7de3d552cdab12c5b3ef1d6040019b3122b50c39ce03c035e` |
| `predictions-benchmarks-cannet-author-projection` | [cannet_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-projection/cannet_author-projection_WV2_rr.zip) | `313d0c76ee39ba8f65c3f62a7ac27f68699dba2b2f89abee237d34e5e567a3ae` |
| `predictions-benchmarks-cannet-author-both` | [cannet_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-cannet-author-both/cannet_author-both_WV2_rr.zip) | `14d000d07a6db7a897e8a2f602441715c50c298d12b834ce4f22c3561bd142b4` |
| `predictions-benchmarks-fusionnet-author-brightness` | [fusionnet_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-brightness/fusionnet_author-brightness_WV2_rr.zip) | `03e04fce16c3d9c3cbd19f4dae660587d8fb7c474f36491277d1ee395a467cda` |
| `predictions-benchmarks-fusionnet-author-projection` | [fusionnet_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-projection/fusionnet_author-projection_WV2_rr.zip) | `d14abe51dc7405df5c06cc70db4680d1388311795d77aec051e03c3e85a63a42` |
| `predictions-benchmarks-fusionnet-author-both` | [fusionnet_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-fusionnet-author-both/fusionnet_author-both_WV2_rr.zip) | `b8b8cbc27ba2068756a472e5d4f8a27e5441abf9aadf2926e8e9ca384a6306a3` |
| `predictions-benchmarks-u2net-author-brightness` | [u2net_author-brightness_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-brightness/u2net_author-brightness_WV2_rr.zip) | `0c566f66dbd95ffa668c5aa6f66ccbfdc0d70e55c07e98cd60918415e946c33f` |
| `predictions-benchmarks-u2net-author-projection` | [u2net_author-projection_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-projection/u2net_author-projection_WV2_rr.zip) | `c69f72cbb003ad87fc5e07ac4c440e5064a68e406e99975b72fe38936e4f3dc6` |
| `predictions-benchmarks-u2net-author-both` | [u2net_author-both_WV2_rr.zip](https://github.com/BIYONGHIYON/CtrS/releases/download/predictions-benchmarks-u2net-author-both/u2net_author-both_WV2_rr.zip) | `b28f61ad233090949751666feaa7a5f7614587d29deb09839f9fed1195ac0ba9` |

CANNet validation exception: all 80 saved MAT predictions passed rescoring. All 12 means differed from the archived experiment at four decimal places. Against the existing author Release, 13/20 original scenes exceeded 0.001 dB; maximum 0.049442652 dB (scene 3). Input and weights SHA-256 matched. The historical Release used upstream run_test; this run used the CtrS adapter. An upstream rerun still exceeded the threshold on two scenes, and historical upstream repeats also varied. K-means variability is a possible contributor; the precise cause of the discrepancies was not isolated.

</details>
