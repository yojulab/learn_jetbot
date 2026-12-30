# Ch01. Roofline 프로파일링, 프루닝 & Truncated SVD 압축

## 1. 단원 학습 목표 & 아키텍처 위치

딥러닝 최적화의 첫 단계는 무작정 모델을 줄이는 것이 아니라 **연산 병목(Compute-bound) vs 메모리 대역폭 병목(Memory-bound)** 을 정량적으로 진단한 뒤 적합한 압축 기법을 적용하는 것입니다.

- 레이어별 MACs, 메모리 이동량(Bytes), Arithmetic Intensity(AI = FLOPs / Bytes)를 계산해 Roofline 병목을 분류합니다.
- 분산 학습 배치 확장 시 선형 학습률 스케일링(Linear LR Scaling Rule)을 적용합니다.
- 비구조적 L1 크기 프루닝(Unstructured Magnitude Pruning), 구조적 채널 프루닝(Structured Channel Pruning), Truncated SVD 저랭크 분해의 압축률과 재구성 오차를 비교합니다.

## 2. 아키텍처 / 파이프라인 다이어그램 (Mermaid)

```mermaid
flowchart LR
    M["레이어 스펙 / 가중치\n(W: m x n)"] --> PROF["Roofline 프로파일러\n(MACs / AI / Bottleneck)"]
    M --> L1["비구조적 L1 프루닝\n(Sparsity Mask)"]
    M --> CH["구조적 채널 프루닝\n(Channel Norm)"]
    M --> SVD["Truncated SVD\n(U @ S @ Vt)"]
    L1 --> CMP["압축률 & 재구성 오차\n(Relative Fro Error)"]
    CH --> CMP
    SVD --> CMP
```

## 3. 디렉터리 및 소스 파일 구조

| 파일 | 역할 |
| :--- | :--- |
| `__init__.py` | 단원 패키지 초기화 |
| `01_beginner.py` | L1 프루닝 및 Truncated SVD 최소 실습 |
| `02_expert.py` | Roofline 병목 분석, 선형 LR 스케일링, 비구조적/구조적 프루닝 vs SVD 정량 비교 |
| `lab_minimal.ipynb` | 입문/전문가 실행 결과 비교용 경량 Jupyter 노트북 |
| `test_ch01.py` | 수치 불변식 및 반환 스키마 검증용 pytest |

## 4. 실습 방식 & 실행 명령어

### Docker 실행
```bash
cd dockers
./run.sh exec app python chapters/ch01_classic_profiling_pruning_svd/01_beginner.py
./run.sh exec app python chapters/ch01_classic_profiling_pruning_svd/02_expert.py
./run.sh exec app pytest chapters/ch01_classic_profiling_pruning_svd/test_ch01.py -v
```

### 로컬 실행
```bash
PYTHONPATH=. python chapters/ch01_classic_profiling_pruning_svd/01_beginner.py
PYTHONPATH=. python chapters/ch01_classic_profiling_pruning_svd/02_expert.py
PYTHONPATH=. pytest chapters/ch01_classic_profiling_pruning_svd/test_ch01.py -v
```

### AI CLI 실습 프롬프트 (3선)
1. "Arithmetic Intensity가 하드웨어 Ridge Point보다 낮은 레이어에서 가중치 프루닝과 양자화 중 어느 쪽이 더 효과적인지 설명해줘."
2. "비구조적 희소성(Unstructured Sparsity)이 70%여도 일반 GPU에서 실제 지연시간이 잘 줄지 않는 이유를 설명해줘."
3. "Truncated SVD에서 랭크 `k`가 파라미터 수를 줄이려면 만족해야 하는 조건식 `k*(m+n) < m*n`을 유도해줘."

## 5. 핵심 체크리스트 & 실무 팁

- [ ] FLOPs를 `2 * MACs` 기준으로 일관되게 계산해 AI 단위를 맞추었는가?
- [ ] Truncated SVD 적용 시 랭크 `k`가 너무 커서 오히려 파라미터가 증가하는지 사전 체크했는가?
- [ ] 선형 LR 스케일링 적용 시 초기 발산을 막는 Warmup 전략을 함께 고려했는가?
- [ ] 실무 팁: 엣지 GPU(Jetson 등)에서는 비구조적 프루닝보다 구조적 채널 프루닝이나 저랭크 분해가 실제 추론 속도 향상에 훨씬 유리합니다.
