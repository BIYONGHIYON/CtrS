# SSA-MRN 자료 안내

[연구 소개](../README.md) · [성능 개선 실험 표](experiments/performance/README.md) · [판정 기준](docs/judgement_criteria.md) · [작업 규칙](../AGENTS.md)

## 문서 찾기

| 찾는 것 | 위치 |
|---|---|
| 기준 모델과 대표 결과 | [연구 소개](../README.md) |
| 실험 목록과 결과 | [성능 개선](experiments/performance/README.md) · [SSAI 개선](experiments/ssai/README.md), [가변 배율 확장](experiments/variable_scale/README.md) |
| 다른 모델을 우리 환경에서 평가한 결과 | [다른 팬샤프닝 모델 평가](benchmarks/README.md) |
| 팬샤프닝·SSA-MRN·지표 설명 | [연구 설명](docs/research.md) |
| 기준 모델 이미지·수치 전체 | [SMOC 결과 이미지](docs/smoc_result_images.md) · 이전 기준 C2MS-SP: [이미지](docs/c2ms_sp_result_images.md) · 이전 기준 C2MS: [이미지](docs/c2ms_result_images.md), [수치](docs/c2ms_evaluation_tables.md), [MATLAB 재평가](docs/c2ms_matlab_evaluation_tables.md) |
| 논문 보고값 조사 | [QB·GF2·WV3·WV2](docs/pansharpening_survey/QB_GF_WV2_WV3_팬샤프닝_성능조사_2026-10-27.md) · [QB](docs/pansharpening_survey/QB_팬샤프닝_성능조사_2026-10-27.md) |
| 보고서 양식 | [실험](docs/experiment_template.md) · [다른 모델 평가](docs/benchmark_template.md) |
| 결과 비교 사이트 | [CtrS Viewer 열기](https://biyonghiyon.github.io/CtrS/) · [실행·배포 안내](viewer/README.md) |
| 공식 코드와 원 논문 | [references](references/README.md) |

## 폴더 구조

```text
SSA-MRN/
├── experiments/
│   ├── catalog.json           전체 실험 목록 (실험 표의 원본)
│   └── <분야>/                performance · ssai · variable_scale
│       ├── README.md          분야 페이지와 실험 표
│       └── <번호>_<변경명>/
│           ├── README.md      보고서
│           ├── model.py · train.py · run.py · evaluate.py · prepare.py · config.json   (필요한 것만)
│           ├── results/       수치·학습 기록·그래프·이미지
│           ├── provenance/    학습 당시 소스·설정 (바꾸지 않음)
│           └── manifest.json  보관 파일의 경로·크기·SHA-256
├── benchmarks/<모델>/          다른 팬샤프닝 모델 평가
├── common/                    공유 도구 (데이터·모델·지표·평가·검증)
├── data/                      학습·평가 데이터 (Git 제외)
├── docs/                      판정 기준, 양식, 기준 모델 자료
├── references/                공식 코드(하위 모듈)와 원 논문
├── tests/
└── viewer/                    결과 비교 사이트
```

## 환경

저장소 루트에서 실행합니다.

```bash
git submodule update --init SSA-MRN/references/upstream
python -m pip install -r SSA-MRN/requirements.txt
```

데이터는 `SSA-MRN/data/`에 두거나 실행 옵션으로 경로를 지정합니다.

## 결과 확인

실험 폴더의 `README.md`에서 방법과 판정을, `results/`에서 지표·학습 기록·이미지를 확인할 수 있습니다. 표와 실험 목록의 일치 여부는 저장소 루트에서 검사합니다.

```bash
python SSA-MRN/common/index.py --check
```
