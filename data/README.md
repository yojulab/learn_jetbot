# `learn_jetbot` 실습 데이터셋 안내 (`data/`)

오프라인·결정론적(`seed=42`) 실습을 위해 `python -m shared.lecture_data`로 생성된 표준 자산입니다.

| 파일 경로 | 형식 | 설명 | 사용 챕터 |
| :--- | :--- | :--- | :--- |
| `models/conv_mlp_weights.npz` | NumPy NPZ | 저랭크 FC 가중치(`fc_lowrank_w`), Conv/Linear+BN 파라미터, 엣지 프로젝션 가중치, Teacher/Student 로짓 및 Feature | Ch01, Ch02, Ch03, Ch04 |
| `calib/activation_batches.npz` | NumPy NPZ | 정규/ReLU 활성값, 이상치 채널 포함 보정 텐서(`act_outliers`), 융합 검증 입력, 엣지 추론 배치 입력 | Ch02, Ch03, Ch04 |
| `workloads/serving_arrivals.json` | JSON | Poisson 도착 타임스탬프, 레이어별 양자화 민감도, 경량 백본 Pareto 후보군 | Ch02, Ch03, Ch04 |
| `outputs/` | (`.gitignore`) | 실행 중 생성되는 벤치마크/양자화/프로파일링 JSON 산출물 | Ch01–Ch04 |

## 재생성 명령

```bash
python -m shared.lecture_data
```
