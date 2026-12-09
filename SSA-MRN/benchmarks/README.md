# 다른 팬샤프닝 모델 평가

다른 연구의 팬샤프닝 모델을 우리 환경(같은 데이터 분할·test 장면·정규화·지표 코드)에서 직접 학습·평가해 기준 모델 SMOC와 비교한 기록입니다. 우리 모델을 바꾼 실험은 [성능 개선](../experiments/performance/README.md)에서 볼 수 있습니다.

[모델 목록](catalog.json) · [논문 보고값 조사](../docs/pansharpening_survey/QB_GF_WV2_WV3_팬샤프닝_성능조사_2026-10-27.md)

<a id="models"></a>

## 평가 표

최근에 등록한 모델이 위입니다. 판정은 붙이지 않고 같은 시드 SMOC와의 RR 차이를 숫자로 적습니다. 저자 시드가 없으면 SMOC 3시드 평균과 비교합니다. 기존 평가의 절대 수치는 그대로 두고, 아래 차이만 SMOC로 다시 집계했습니다. 개별 보고서·수치·이미지의 C2MS-SP 비교는 당시 기록으로 보존합니다.

| 모델 | 출처·학습 조건 | 확인된 결과 | 상태 |
|---|---|---|:---:|
| [ADWM](adwm/README.md)<br>[김경찬·이병현] | CVPR 2025 · 저자 WV3, WV2 전이 · QB 200·GF2 500에폭 직접 학습 seed 42 · 실제 MATLAB 채점 | QB 38.523 (SMOC seed 42 +0.156), GF2 49.580 (+0.161), WV3 37.858 dB; WV2 전이 29.601 dB. 네 센서 고정 6장면 이미지 | 평가 완료 |
| [GPT Image 2.6 Sunburst](gpt_image_2_6/README.md)<br>[센서별 담당](#generative) | 생성형 이미지 모델 · `zeroshot` 학습 없음·단일 실행 · RGB 3밴드 실제 MATLAB 채점 | RGB RR PSNR QB 31.170, GF2 36.893, WV3 31.555, WV2 31.030 dB. 네 센서 각 20장·정답 없는 지표·고정 6장면 이미지 | 평가 완료 |
| [Nano Banana 2.1](nano_banana_2_1/README.md)<br>[센서별 담당](#generative) | 생성형 이미지 모델 · `zeroshot` 학습 없음·단일 실행 · RGB 3밴드 실제 MATLAB 채점 | RGB RR PSNR QB 29.626, GF2 33.114, WV3 29.223, WV2 30.194 dB. 네 센서 각 20장·정답 없는 지표·고정 6장면 이미지 | 평가 완료 |
| [FusionNet](fusionnet/README.md)<br>[김윤지] | 저자 QB·WV3, WV2 전이 · GF2 직접 학습 seed 42 · 실제 MATLAB 채점 | QB 31.485, GF2 45.547, WV3 32.519 dB; WV2 전이 27.058 dB. 네 센서 고정 6장면 이미지. GF2 peak 1023 기준 39.522 dB | 평가 완료 |
| [ARConv](arconv/README.md)<br>[김윤지] | CVPR 2025 · `author` 저자 사전 학습 모델 · 실제 MATLAB 채점 | QB 38.425, GF2 49.385, WV3 39.167 dB. SMOC 3시드 평균 대비 각각 +0.081, -0.067, +0.031 dB; WV2 전이(참고) 29.853 dB(-2.158). 네 데이터셋 고정 6장면 이미지 | 평가 완료 |
| [U2Net](u2net/README.md)<br>[송준현] | ACM MM 2023 · 저자 WV3·WV2 전이, QB·GF2 360에폭 seed42 · micro4×누적4(논문 학습법 차이) · 실제 MATLAB | QB 36.500 (SMOC seed42 −1.868), GF2 48.906 (−0.513), WV3 38.844 (SMOC 3시드 평균 −0.292), WV2 30.497 dB (−1.515). 네 센서 고정 6장면 | 평가 완료 |
| [CANNet](cannet/README.md)<br>[이병현] | CVPR 2024 · `author` 저자 사전 학습 모델 평가(재학습 없음) · Kaggle T4 · 실제 MATLAB 채점 | QB RR PSNR 38.261(SMOC 평균 대비 -0.083 dB), GF2 49.274(-0.178), WV3 38.977(-0.159). WV3는 논문값 재현, QB·GF2는 논문보다 조금 낮음 | 평가 완료 |

<a id="generative"></a>

## 생성형 이미지 모델 시험

기업 멘토링의 "LLM·멀티모달 모델과 비교하고, 할루시네이션도 실제로 측정하라"는 피드백에 따라, 이미지를 출력하는 생성형 모델 두 개(GPT Image 2.6 Sunburst 품질 high, Nano Banana 2.1 1K)로 학습 없이 팬샤프닝을 시험했습니다. FLUX 2 [pro]는 크레딧 한도 때문에 하지 않습니다. 센서 하나를 한 사람이 맡아 두 모델로 RR test 20장씩 만들고 MATLAB 채점과 결과 확인을 마쳤습니다([#209](https://github.com/BIYONGHIYON/CtrS/issues/209) QB · [#210](https://github.com/BIYONGHIYON/CtrS/issues/210) GF2 · [#211](https://github.com/BIYONGHIYON/CtrS/issues/211) WV3 · [#212](https://github.com/BIYONGHIYON/CtrS/issues/212) WV2).

**완료 범위:** 두 모델 × 네 센서 × 20장, 총 160장입니다. RGB 채점·검사·고정 6장면 이미지를 모델별 보고서에 정리했습니다. 수치는 위 평가 표와 모델별 보고서에서 확인합니다. PSNR은 밴드 평균·peak 2047입니다.

**실제 평가자:** QB 이병현 · GF2 김윤지 · WV3 김경찬 · WV2 송준현입니다. QB·GF2는 API, WV3는 웹 화면으로 생성했고, WV2는 고정 설정·프롬프트 사용을 확인받은 제공 원본을 평가했습니다. 생성 경로와 확인 범위는 센서별 `generation.json`에 있습니다.

- **입력:** 모두 같은 입력을 사용했습니다. 1번 이미지는 데이터셋 LMS의 RGB 밴드, 2번 이미지는 PAN이며 둘 다 1024×1024 PNG입니다. 정답은 입력을 만들 때도 밝기 범위를 정할 때도 쓰지 않습니다.
- **생성:** QB·GF2의 API 생성에는 `common/genimage_io.py generate`를 썼습니다. 프롬프트와 설정은 고정했으며 생성 경로는 센서별 기록에 있습니다.
- **되돌리기와 채점:** 받은 이미지는 `common/genimage_io.py restore`로 256×256 DN `.mat`과 zip으로 바꿉니다. 이 모델들은 RGB 3장만 출력하므로 `matlab-benchmark-author.yml`의 `bands: rgb`로 정답의 RGB 밴드에서만 채점합니다. 4·8밴드 전체 수치와 섞지 않으며 루트 README 비교 표에는 넣지 않습니다. [결과 비교 사이트](https://biyonghiyon.github.io/CtrS/)에서는 SMOC와 같은 RGB 3밴드로 계산해 비교합니다.
- **[변환 한계 대조군](genimage_identity/README.md):** 1번 이미지를 모델 없이 그대로 되돌린 결과입니다. RGB 3밴드 실제 MATLAB PSNR은 QB 29.216, GF2 37.953, WV3 29.225, WV2 27.695 dB이고, 생성형 모델은 이 값을 넘어야 PAN의 세부를 넣었다고 볼 수 있습니다.
- **정답 없는 지표:** `common/genimage_io.py checks`가 관측 일치 오차, PAN 구조 일치도, 위치 어긋남을 장면별로 계산하고 정답의 같은 값을 함께 적습니다.

## 폴더 구조

```text
benchmarks/
├── README.md                  이 안내와 평가 표
├── catalog.json               모델별 출처·라이선스·평가자·상태
└── <모델>/                    소문자 snake_case 모델 이름 (예: adwm, cannet, lformer)
    ├── README.md              보고서 (docs/benchmark_template.md)
    ├── config.json            출처·고정 커밋·라이선스·설정별 학습 조건
    ├── model.py               어댑터: build(bands, sensor, setting, seed)
    ├── train.py               우리 데이터로 학습할 때만
    ├── upstream/              공식 코드 Git 하위 모듈 (고정 커밋, 수정 금지)
    ├── results/
    │   ├── <설정>_<센서>_s<시드>/metrics.json   장면별 RR·FR 지표
    │   ├── <설정>_<센서>_s<시드>/history.json   우리 학습의 에폭별 기록
    │   ├── summary_smoc.json  시드 평균과 같은 시드 SMOC와의 차이
    │   ├── learning.png       학습·validation 곡선
    │   └── images_smoc/<설정>_<센서>_s<시드>/          고정 6장면 두 형식
    ├── provenance/            환경, 공식 코드 수정분(upstream.diff), 원본 학습 설정
    └── manifest.json          보관 파일 경로·크기·SHA-256
```

## 평가 방법

- `author`는 저자가 학습한 모델을 평가한 결과이며, 저자 학습 데이터가 우리 분할과 다를 수 있습니다.
- `retrain`은 공식 코드와 논문 설정으로 우리 데이터에서 직접 학습한 결과입니다. 기준 시드는 42이며, 평가에 사용할 에폭은 validation으로 골랐습니다.
- PanCollection의 같은 test 분할에서 RR·FR 각 20장을 평가했습니다. 정규화는 QB·WV3·WV2 2047, GF2 1023입니다. WV2는 WV3 학습 모델을 적용한 전이 결과입니다.
- RR 표는 MATLAB R2025b에서 DLPan-Toolbox(`a34f884`)의 `score_suite.m`으로 채점한 수치입니다. 같은 예측 배열에서 Python 지표와의 차이도 확인했습니다. 모델별 수치는 각 보고서의 `results/matlab.json`에 있습니다.
