# KG-40 评测结果目录

- [`rule_20261221/`](rule_20261221/)：现行对齐与本体闭包规则（L1 / L2 / L3）下的全量单模型评测与多模型横向对比汇总（[`kg40_model_comparison.md`](rule_20261221/kg40_model_comparison.md)、[`kg40_model_comparison.json`](rule_20261221/kg40_model_comparison.json)）。
- [`kg40_qwen38_qwen4_final_cases.html`](kg40_qwen38_qwen4_final_cases.html)：离线单文件交互式病例对比页（由 `python3 benchmarks/inference/build_kg40_final_cases_html.py` 生成）。

## 常用重算命令（纯 CPU）

```bash
# 重新生成多模型横向对比总表
python3 benchmarks/inference/compare_kg40_models.py

# 重新生成交互式病例 HTML 页面
python3 benchmarks/inference/build_kg40_final_cases_html.py
```
