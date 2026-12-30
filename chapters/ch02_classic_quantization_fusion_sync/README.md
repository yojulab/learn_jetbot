# Ch02. FP16/INT8 양자화, Conv/Linear+BN 융합 & 동기 지연

- **입력 자산**: `data/models/conv_mlp_weights.npz`, `data/calib/activation_batches.npz`, `data/workloads/serving_arrivals.json`
- **핵심 구현**: FP32→FP16/INT8(Symmetric/Affine) SQNR 비교, Conv2d+BN 및 Linear+BN 폴딩 등가 검증, Poisson 도착 기반 동기 단일 서버 큐잉 지연 시뮬레이션
- **산출물**: `data/outputs/ch02_quant_fusion.json`

## 4가지 실행 모드

```bash
python -m shared.lecture_data
python chapters/ch02_classic_quantization_fusion_sync/01_beginner.py
python chapters/ch02_classic_quantization_fusion_sync/02_expert.py
pytest chapters/ch02_classic_quantization_fusion_sync -v
```
