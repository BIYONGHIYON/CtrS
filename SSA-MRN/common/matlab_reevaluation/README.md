# 성능 53·54번 MATLAB 재평가 기록

[수치 표](../../docs/c2ms_matlab_evaluation_tables.md)에 발표에 사용한 결과를 보관했습니다.

- 실험 53: QB C0·C2·F1·C2MS 각 seed42·43·44, F1MS seed42 — 13개 기존 모델
- 실험 54: GF2·WV3·WV2 전이의 C0·C2MS 각 seed42·43·44 — 18개 평가
- 각 모델마다 원래 RR20·FR20 전체 장면을 재추론하고 RR·RR2·FR_WALD·FR을 실제 MATLAB으로 채점합니다. WV2는 WV3에서 학습한 모델을 사용했습니다.

## 실제 계산

1. 기존 보고서와 같은 데이터 파일을 SHA-256으로 확인합니다. PanCollection 공개 과거 버전을 고정하며 WV3 RR은 그 파일의 원래 해시가 일치하는 별도 버전을 사용합니다. 최신 파일을 임의로 대입하지 않습니다.
2. 저장된 모델의 동일 예측 배열을 `.mat`로 내보냅니다. Python 기존 지표도 그 배열에서 다시 계산합니다.
3. 고정 DLPan commit의 원본 `indexes_evaluation.m`과 `indexes_evaluation_FS.m`를 실제 MATLAB에서 호출합니다. Q·SAM·ERGAS·SCC·Q2n 및 Dλ·Ds·QNR은 이 함수의 반환값입니다.
4. PSNR은 DLPan wrapper의 반환 지표가 아닙니다. MATLAB에서 global MSE 기반과 밴드별 dB 평균을 각각 계산해 이름을 나눠 보존합니다. GF2는 peak1023, QB·WV3·WV2는 peak2047을 사용합니다. 기존 GF2 Python peak2047 값과의 차이를 숨기지 않습니다.
5. 기존 Python 재추론 − 과거 보고값(실행환경 차이)과 MATLAB − 같은 예측의 Python(지표 차이)을 별도로 기록합니다. FR_OBS는 기존 Python 관측 연산의 값으로 보존하며 MATLAB 지표라고 표시하지 않습니다.

기본 조건은 기존 결과처럼 전체 장면·crop 없음·출력 clipping 없음입니다. 수동 실행에서 cut_bounds·dim_cut·clip_output을 바꿀 수 있습니다. dim_cut은 DLPan의 정확한 MATLAB 인덱스이며 `dim_cut:end-dim_cut`입니다. th_values의 상한은 원본 코드대로 `2^bits`입니다. 설정을 바꾸면 기존 수치와의 차이는 순수한 구현 차이가 아니므로 그 사실을 report에 표시합니다. QNR은 원본 flag_orig_paper=0의 Toolbox 1.0 방식입니다. HQNR·원 논문 QNR과 혼합하지 않습니다.
