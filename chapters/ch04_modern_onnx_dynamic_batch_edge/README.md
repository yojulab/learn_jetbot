# Ch04. ONNX 동적 배치 어댑터 & 엣지 벤치마크

## 1. 단원 학습 목표 & 아키텍처 위치

최적화된 모델을 실제 엣지 서빙 환경에 배포할 때는 **동적 배치 축(Dynamic Batch Axis)** 을 안전하게 검증하고, **비동기 Dynamic Batching** 으로 처리량(RPS)과 지연시간(p50/p95/p99) 사이의 균형을 맞추며 VRAM 예산 안에 유지해야 합니다.

- ONNX/TensorRT 호환 인터페이스로 입력 shape와 동적 배치 축(`[1..max_batch]`)을 검증하는 런타임 어댑터를 구성합니다.
- `asyncio` 기반 Dynamic Batching 엔진(`max_batch_size`, `max_latency_ms`)으로 개별 요청을 마이크로 배치로 묶어 처리합니다.
- `p50/p95/p99` 지연시간, 처리량(RPS), 추정 VRAM 예산 사용률을 계측해 배포 가능 여부를 판정합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    REQ["동시 추론 요청\n(Batch=1..N)"] --> Q["asyncio 배치 큐\n(max_batch / max_latency)"]
    Q --> ADP["ONNX/TRT 호환 어댑터\n(Dynamic Axis 검증)"]
    ADP --> ENG["행렬 추론 엔진\n(Batch Exec)"]
    ENG --> BM["엣지 벤치마크\n(p50/p95/p99 / VRAM / RPS)"]
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | 동적 배치 축 검증 및 정적 vs 배치 추론 처리량 비교 실습 |
| `02_expert.py` | ONNX/TRT 호환 어댑터, asyncio Dynamic Batching 엔진 및 p50/p95/p99·VRAM 벤치마크 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch04.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch04_modern_onnx_dynamic_batch_edge/01_beginner.py
./run.sh exec app python chapters/ch04_modern_onnx_dynamic_batch_edge/02_expert.py
./run.sh exec app pytest chapters/ch04_modern_onnx_dynamic_batch_edge/test_ch04.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch04_modern_onnx_dynamic_batch_edge/01_beginner.py
PYTHONPATH=. python chapters/ch04_modern_onnx_dynamic_batch_edge/02_expert.py
PYTHONPATH=. pytest chapters/ch04_modern_onnx_dynamic_batch_edge/test_ch04.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "Dynamic Batching에서 `max_latency_ms`가 너무 작거나 너무 클 때 p99 지연시간과 처리량이 어떻게 변하는지 설명해줘."
2. "ONNX Export 시 `dynamic_axes={'input': {0: 'batch_size'}}`를 누락하면 서빙 단계에서 발생하는 오류를 정리해줘."
3. "Jetson Orin Nano 같은 제한된 VRAM 환경에서 FP16/INT8 변환과 배치 크기 상한을 결정하는 공식을 제안해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] 배치 축 외의 특성 차원(예: `feature_dim`) 불일치 요청을 즉시 예외로 차단했는가?
- [ ] `asyncio` 배치 워커가 `max_latency_ms` 타임아웃 시 부분 배치를 즉시 플러시하는가?
- [ ] 평균 지연시간뿐 아니라 꼬리 지연(`p95`, `p99`)과 VRAM 예산 초과 여부를 함께 리포트했는가?
- [ ] 실무 팁: 엣지 배포 전에는 워밍업(Warmup) 실행을 3~5회 수행한 뒤 p50/p95/p99를 측정해야 초기 컴파일 지연을 제외할 수 있습니다.
