# Ch01. Roofline 프로파일링, DP/DDP 통신 비용, 연산자 융합, 프루닝 & Truncated SVD

- **입력 자산**: `data/models/conv_mlp_weights.npz`
- **핵심 구현**: MACs/Roofline 병목 프로파일러, DataParallel vs DDP(Ring-AllReduce) 통신 비용 비교, 그래프 연산자 융합 컴파일 패스, 비구조적 L1 / 구조적 채널 프루닝 & Truncated SVD
- **산출물**: `data/outputs/ch01_profiling.json`

## 4가지 실행 모드

```bash
python -m shared.lecture_data
python chapters/ch01_classic_profiling_pruning_svd/01_beginner.py
python chapters/ch01_classic_profiling_pruning_svd/02_expert.py
pytest chapters/ch01_classic_profiling_pruning_svd -v
```
