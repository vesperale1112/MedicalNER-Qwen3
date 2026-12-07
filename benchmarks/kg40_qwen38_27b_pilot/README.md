# Qwen3.8-27B KG40 临时评测目录（`kg40_qwen38_27b_pilot`）

本目录完全独立于仓库原有 `benchmarks/inference/`、`benchmarks/predictions/` 与 `benchmarks/result/`，用于存放本次 **`Qwen3.8-27B` 实体 LoRA（阶段 1）+ 原生 `Qwen3.8-27B` 底座（阶段 2，无 LoRA）** 在 40 篇 KG 数据上的临时推理脚本、断点产物、日志与评测报告。

## 核心配置

| 维度 | 默认配置 |
| --- | --- |
| 底座模型 | `/aistor/sjtu/hpc_stor01/home/wangxiran/models/Qwen3.8-27B`（52 GB BF16） |
| 阶段 1（实体） | `outputs/qwen38_27b_schema1115_two_stage/entities`（LoRA 激活，自动校验 `adapter_final_sha256`） |
| 阶段 2（关系） | 默认 `base` 模式：同进程通过 `model.disable_adapter()` 零显存开销切换为原生 `Qwen3.8-27B`；也支持 `--skip-relations`（仅实体）或未来 `--stage2-mode adapter --relation-adapter <path>` |
| 推理 Schema | `v3.1.0`（`schemas/v3.1.0/schema1026.xlsx`，16 类实体 / 60 条关系规则），保留与训练一致的 Prompt 头部结构，超纲实体（如 1115 新增的 `Prognosis`/`Predisposing Factor`）自动过滤并记入诊断 |
| 切窗参数 | `short_chars=3200`，`window_overlap=600`（与本次训练 `STAGE_RELEASE.json` 一致） |
| 阶段 2 容错 | 开启原生底座输出清洗（自动剥离 markdown fence、空行、表头、`NONE`）+ 单行容错；即使某篇关系窗口失败也保留已完成的阶段 1 实体参与评测 |
| 硬件与镜像 | `hub.szaic.com/sjtu/sjtu_wumengyue-xiranwang-medicalner-qwen3:v3.0`，**2× Ascend 910B（`-g 2 -c 40 -m 240G`）**，`device_map="balanced"` 均匀切分，启用 `npu_flash_attn.py` 与 `npu_gated_delta_rule.py` |

## 输出路径（全部隔离在本目录下）

- 预测文件：`benchmarks/kg40_qwen38_27b_pilot/predictions/kg40_qwen38_27b_ent_lora_rel_base.json`
- 断点与 trace：`benchmarks/kg40_qwen38_27b_pilot/predictions/kg40_qwen38_27b_ent_lora_rel_base_run/`
- 评测汇总：`benchmarks/kg40_qwen38_27b_pilot/result/kg40_qwen38_27b_ent_lora_rel_base_evaluation.md`
- 逐参考详细 JSON：`benchmarks/kg40_qwen38_27b_pilot/result/kg40_qwen38_27b_ent_lora_rel_base_eval/`
- 作业日志：`benchmarks/kg40_qwen38_27b_pilot/logs/`

## 在调试机提交运行

登录 `szaic-hpc-debug-0003`，进入仓库根目录：

```bash
cd /aistor/sjtu/hpc_stor01/home/wangxiran/projects/MedicalNER-Qwen3

# 1. 先 dry-run 核对完整 vc submit 命令
bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --dry-run

# 2. 建议先跑 2 篇 smoke test 验证 2×NPU 加载、LoRA 指纹、disable_adapter() 与速度
bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --limit 2

# 3. 正式提交全量 40 篇推理 + 自动一致性评测
bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh
```

可选命令：

```bash
# 仅跑阶段 1 实体（跳过阶段 2 关系）
bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --skip-relations

# 对比 ep1 checkpoint（checkpoint-2038）
bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --suffix ep1 \
    --entity-adapter outputs/qwen38_27b_schema1115_two_stage/entities/checkpoint-2038

# 如需切 eager 注意力排查算子
bash benchmarks/kg40_qwen38_27b_pilot/submit_kg40_pilot_npu.sh --attn-impl eager

# 单独重跑纯 CPU 评测
python3 benchmarks/kg40_qwen38_27b_pilot/evaluate_pilot.py
```

## 本地无权重单元测试

```bash
python3 -m unittest discover -s benchmarks/kg40_qwen38_27b_pilot -p 'test_*.py' -v
```
