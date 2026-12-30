# Ch03. 지식 증류(KD), PTQ/QAT & 혼합 정밀도 할당

## 1. 단원 학습 목표 & 아키텍처 위치

단순 균일 양자화에서 발생하는 정확도 손실을 극복하기 위해, 현대 딥러닝 최적화의 3대 기둥인 **지식 증류(Knowledge Distillation)**, **보정 기반 PTQ / STE QAT**, **민감도 기반 혼합 정밀도(Mixed-Precision)** 를 구현하고 정량 비교합니다.

- Temperature Softmax KL-Divergence($T^2$ 스케일링) + 중간 Feature MSE 정렬 손실로 Teacher→Student 증류를 수행합니다.
- 이상치(Outlier)가 섞인 분포에서 `MinMax` vs `Percentile(99.5%)` vs `KL-Divergence` PTQ 보정 기법을 SQNR로 비교하고, Straight-Through Estimator(STE) QAT 업데이트를 확인합니다.
- 레이어별 양자화 민감도(Sensitivity)에 따라 `INT8` / `FP16` 정밀도를 자동 배분해 평균 비트폭과 목표 오차를 맞춥니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    T["Teacher 로짓/피처"] --> KD["KD 손실\n(T^2 KL-Div + Feat MSE)"]
    X["이상치 포함 활성값"] --> PTQ["PTQ 보정 비교\n(MinMax / P99.5 / KL)"]
    PTQ --> QAT["STE Fake-Quant QAT\n(Gradient Pass-Through)"]
    QAT --> MP["민감도 기반 혼합 정밀도\n(INT8 vs FP16 Allocator)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | Temperature Softmax KL-Div 지식 증류 손실 최소 실습 |
| `02_expert.py` | KD + 중간 피처 정렬, MinMax/Percentile/KL PTQ 비교, STE QAT, 혼합 정밀도 할당 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch03.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch03_modern_distillation_ptq_qat/01_beginner.py
./run.sh exec app python chapters/ch03_modern_distillation_ptq_qat/02_expert.py
./run.sh exec app pytest chapters/ch03_modern_distillation_ptq_qat/test_ch03.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch03_modern_distillation_ptq_qat/01_beginner.py
PYTHONPATH=. python chapters/ch03_modern_distillation_ptq_qat/02_expert.py
PYTHONPATH=. pytest chapters/ch03_modern_distillation_ptq_qat/test_ch03.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "Knowledge Distillation의 KL-Divergence 항에 `T^2`를 곱해 주어야 하는 그래디언트 크기 관점의 이유를 유도해줘."
2. "활성값에 소수의 극단적 이상치(Outlier)가 존재할 때 MinMax PTQ가 SQNR을 크게 떨어뜨리는 원리를 설명해줘."
3. "STE(Straight-Through Estimator)가 반올림 연산의 0 그래디언트 문제를 어떻게 우회하는지 수식으로 정리해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] Softmax 계산 시 `logits - max(logits)`를 빼서 지수 오버플로우를 방지했는가?
- [ ] KL-Divergence 계산 시 로그 입력에 `1e-12` 클리핑을 적용했는가?
- [ ] 혼합 정밀도 할당 시 첫 레이어와 마지막 출력 헤드처럼 민감도가 높은 레이어를 FP16으로 보호했는가?
- [ ] 실무 팁: 먼저 Percentile/KL PTQ로 빠르게 베이스라인을 만들고, 정확도 하락이 기준치를 넘을 때만 민감한 레이어를 FP16으로 승격하거나 QAT를 수행하세요.
