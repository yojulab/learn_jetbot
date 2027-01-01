# Ch03. 지식 증류, Pareto 백본 선택, PTQ/QAT & 혼합 정밀도

- **입력 자산**: `data/models/conv_mlp_weights.npz`, `data/calib/activation_batches.npz`, `data/workloads/serving_arrivals.json`
- **핵심 구현**: Temperature Softmax KL + 중간 Feature MSE 지식 증류, 경량 백본 Pareto Frontier 선택기, MinMax/Percentile/KL PTQ, STE QAT, 민감도 기반 혼합 정밀도 할당
- **산출물**: `data/outputs/ch03_quant_allocation.json`

## 4가지 실행 모드

```bash
python -m shared.lecture_data
python chapters/ch03_modern_distillation_ptq_qat/01_beginner.py
python chapters/ch03_modern_distillation_ptq_qat/02_expert.py
pytest chapters/ch03_modern_distillation_ptq_qat -v
```
