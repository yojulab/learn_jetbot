# Ch02. 양자화(INT8 SQNR), 연산자 융합 & 동기 큐잉 지연

## 1. 단원 학습 목표 & 아키텍처 위치

이 단원에서는 엣지 추론 최적화의 핵심인 INT8 양자화와 연산자 융합(Operator Fusion)을 수학적으로 검증하고, 동기(Synchronous) 단일 요청 서빙의 큐잉 지연 누적 문제를 정량적으로 확인합니다.

- FP32 텐서를 INT8 Symmetric(대칭) 및 Affine(비대칭) 방식으로 양자화·역양자화하고 `SQNR(dB)`를 측정합니다.
- `Linear/Conv + BatchNorm` 연산을 단일 가중치·편향으로 융합(Folding)하여 출력 등가성(오차 ~1e-6 이하)을 확인합니다.
- 도착 간격보다 처리 시간이 긴 동기 단일 요청 서버에서 대기열 지연(Queuing Latency)이 선형 누적되는 현상을 시뮬레이션합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    W["FP32 가중치/활성값"] --> Q["INT8 양자화\n(Symmetric / Affine)"]
    Q --> SQNR["SQNR(dB) 검증\n(신호 대 양자화 잡음)"]
    W --> FUSE["Linear/Conv + BN 융합\n(Equivalent Fold)"]
    FUSE --> SYNC["동기 단일 요청 큐\n(Latency Buildup)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | FP32→INT8 Symmetric 양자화 및 SQNR 최소 실습 |
| `02_expert.py` | Symmetric vs Affine SQNR 비교, Linear+BN 융합 등가 검증 및 동기 큐잉 지연 누적 데모 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch02.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch02_classic_quantization_fusion_sync/01_beginner.py
./run.sh exec app python chapters/ch02_classic_quantization_fusion_sync/02_expert.py
./run.sh exec app pytest chapters/ch02_classic_quantization_fusion_sync/test_ch02.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch02_classic_quantization_fusion_sync/01_beginner.py
PYTHONPATH=. python chapters/ch02_classic_quantization_fusion_sync/02_expert.py
PYTHONPATH=. pytest chapters/ch02_classic_quantization_fusion_sync/test_ch02.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "Symmetric 양자화와 Affine 양자화가 비대칭 분포(예: ReLU 출력)에서 SQNR 차이를 만드는 이유를 설명해줘."
2. "추론 시점에 BatchNorm을 Conv/Linear 가중치에 융합해도 수학적으로 동일하지만, 학습 시점에는 융합하지 않는 이유를 정리해줘."
3. "동기 단일 요청 서빙의 큐잉 지연을 완화하기 위해 Ch04의 Dynamic Batching이 어떤 역할을 하는지 설명해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] 양자화 `scale`이 0이 되는 상수 텐서에 대해 안전 폴백(`max(scale, 1e-8)`)을 두었는가?
- [ ] BN 융합 시 `sqrt(var + eps)`를 사용해 0 나누기를 방지했는가?
- [ ] 동기 큐잉 지연 계산 시 `start_time = max(arrival_time, prev_finish_time)`을 정확히 적용했는가?
- [ ] 실무 팁: ReLU 이후 활성값은 비음수(0 이상) 분포를 가지므로 Affine 양자화가 INT8 256 레벨을 훨씬 효율적으로 활용합니다.
