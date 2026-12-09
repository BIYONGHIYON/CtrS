# 32번 당시 Kaggle 실행 기록

## 처음 실행

1. 새 Kaggle Notebook을 만들고 GPU T4×2를 선택합니다.
2. CtrS PAN Sharpening Dataset을 Input에 연결합니다. 파일 경로 기본값은 코드에 포함되어 있습니다.
3. run.py 전체를 하나의 코드 셀에 붙여 넣습니다.
4. 기본값 MODE='train', SEED=42를 유지합니다. 전체 GPU 사전 검사 후 N0·N1 각각100에포크를 학습하고 RR·FR 평가·ZIP 생성을 이어서 수행합니다.
5. Save Version → Save & Run All로 실행합니다. 이 동작은 편집 세션과 별도의 세션에서 실행됩니다. 편집 창의 세모 실행과 별도 버전 실행을 동시에 시작하지 않습니다.
6. 두 군의 preflight_pass를 확인합니다. train 로그의 첫 완전한 에포크 이후 실제 속도 기반 ETA가 나옵니다.

## 로그 의미

- N0: 원본 SSA-MRN입니다.
- N1: MS 기준 가역 밝기·대비 정규화입니다.
- loading_gpu_cache: 각 worker가 train·validation을 자신의 GPU에 적재합니다.
- preflight_pass: 해당 Kaggle 실행에서 유한 forward/backward, N0 원본 대응, 짧은 AMP 중단재개 검사 등을 통과했습니다.
- epoch0_validation: 무작위 초기 모델을 평가합니다. 두 군 초기 출력은 다를 수 있습니다.
- train / epoch_complete: 실제 손실, 업데이트 수, 메모리, 시간과 검증 결과입니다.
- COMPLETE LOCAL OUTPUT: 로컬 산출물·전체 평가·해시·ZIP 확인을 완료했습니다. 원격 보관 완료를 뜻하지 않습니다.

## 검증 범위

이는 실제 데이터 성능 결과가 아닙니다. 실제H5·T4 AMP·GPU상주·장시간 중단재개·RR/FR 수치는 아직 미검증입니다. Kaggle에서 사전 검사 실패 시 임의로 fallback하거나 에러를 무시하지 않습니다.
