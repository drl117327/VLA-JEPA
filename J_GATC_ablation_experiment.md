# J-GATC 消融实验设计与 LIBERO 运行说明

## 1. 实验目的

本消融实验围绕 J-GATC（JEPA-Gated Adaptive Test-Time Compute）展开，目标是回答三个问题：

1. V-JEPA 潜在世界模型产生的预测误差，是否真的能作为执行风险信号？
2. J-GATC 中的自适应 stride、自适应 flow steps、warm-start 分别贡献多少？
3. 在成功率不下降或提升的前提下，J-GATC 是否能减少推理计算量？

本实验只改变推理时的计算调度，不修改模型权重，不做微调、剪枝或量化。

---

## 2. 方法回顾

J-GATC 在推理时重新启用 VLA-JEPA 中原本只在训练阶段使用的 V-JEPA 世界模型：

- 用 V-JEPA encoder / predictor 得到下一步 latent 预测；
- 下一时刻用真实观测计算 latent prediction error，即 `wm_error`；
- 根据 `wm_error` 的运行时分位数，把当前状态分为 low / mid / high 三档；
- 不同档位使用不同的 action chunk stride、flow denoising steps 和 warm-start 策略。

默认档位策略：

| 状态 | stride | flow steps | warm-start |
|---|---:|---:|---|
| low error | 7 | 2 | 是 |
| mid error | 4 | 3 | 是 |
| high error | 2 | 4 | 否 |

原版 VLA-JEPA 使用固定 stride=7、flow=4，且不做 warm-start。

---

## 3. 消融实验矩阵

### 3.1 核心实验

| 编号 | 实验名称 | 关键设置 | 验证内容 |
|---|---|---|---|
| A0 | Original VLA-JEPA | `VLA_J_GATC=0` | 原版基线：stride=7、flow=4、无 JEPA 推理、无 warm-start |
| A1 | Fixed Fast | `VLA_J_GATC=0 VLA_FLOW_STEPS=2` | 只看单纯把 flow 从 4 降到 2 是否掉点 |
| A2 | J-GATC Full | `VLA_J_GATC=1` | 完整方法：自适应 stride + flow + warm-start |
| A3 | Random Gate | `VLA_J_GATC=1 VLA_GATE_MODE=random` | 保留 JEPA 前向开销，但用随机档位代替误差门控，验证 `wm_error` 是否真的有效 |

### 3.2 组件级消融

| 编号 | 实验名称 | 关键设置 | 验证内容 |
|---|---|---|---|
| A4 | J-GATC w/o Warm-start | `VLA_J_GATC=1 VLA_NO_WARMSTART=1` | 去掉 warm-start，验证上一轮轨迹复用的贡献 |
| A5 | J-GATC Fixed Stride | `VLA_J_GATC=1 VLA_FIXED_STRIDE=1` | 固定 stride=7，验证自适应重规划频率的贡献 |
| A6 | Fixed Fast + JEPA Overhead | `VLA_J_GATC=1 VLA_GATE_MODE=fixed_fast VLA_NO_WARMSTART=1` | 始终 stride=7、flow=2，但仍计算 JEPA，用于排除 JEPA 前向本身开销影响 |

> 说明：`J_GATC.md` 中提到的 Oracle gate 目前代码中没有实现，因此不列为必跑实验。

---

## 4. 代码开关说明

当前代码已支持以下环境变量：

| 环境变量 | 作用 |
|---|---|
| `VLA_J_GATC=0/1` | 是否启用 J-GATC，同时控制 server 和 client |
| `VLA_FLOW_STEPS=2` | 仅在 `VLA_J_GATC=0` 时生效，用于固定 flow steps |
| `VLA_GATE_MODE=jepa/random/fixed_fast/fixed_mid/fixed_slow` | 控制门控模式，仅在 `VLA_J_GATC=1` 时生效 |
| `VLA_NO_WARMSTART=1` | 关闭 warm-start |
| `VLA_FIXED_STRIDE=1` | 固定 stride 为 action chunk size |
| `NUM_TRIALS_PER_TASK` | 覆盖每个任务运行的 episode 数，默认 50 |
| `LIBERO_TASKS` | 用 `\|` 分隔要运行的 task suite |
| `RESULT_ROOT` | 结果输出根目录 |
| `VLA_ATTN_IMPLEMENTATION` | 注意力实现，T4 用 `sdpa`；A10 若 flash-attn 可用可用 `flash_attention_2` |

---

## 5. 运行前准备

进入仓库：

```bash
cd /workspace/VLA-JEPA
```

建议先跑一个 pilot，确认流程正常：

```bash
LIBERO_TASKS="libero_10" \
NUM_TRIALS_PER_TASK=5 \
RESULT_ROOT=results_ablation/pilot \
VLA_J_GATC=1 \
bash examples/LIBERO/eval_libero.sh
```

pilot 正常后，再跑完整四个 suite：

```bash
export LIBERO_TASKS="libero_spatial|libero_object|libero_goal|libero_10"
export NUM_TRIALS_PER_TASK=50
```

如果在 A10 上确认 `flash_attn` 可导入，可设置：

```bash
export VLA_ATTN_IMPLEMENTATION=flash_attention_2
```

否则保持：

```bash
export VLA_ATTN_IMPLEMENTATION=sdpa
```

---

## 6. 正式运行命令

每个实验使用不同的 `RESULT_ROOT`，避免结果互相覆盖。

### A0 Original VLA-JEPA

```bash
RESULT_ROOT=results_ablation/a0_original \
VLA_J_GATC=0 \
bash examples/LIBERO/eval_libero.sh
```

### A1 Fixed Fast

```bash
RESULT_ROOT=results_ablation/a1_fixed_fast \
VLA_J_GATC=0 \
VLA_FLOW_STEPS=2 \
bash examples/LIBERO/eval_libero.sh
```

### A2 J-GATC Full

```bash
RESULT_ROOT=results_ablation/a2_jgatc \
VLA_J_GATC=1 \
bash examples/LIBERO/eval_libero.sh
```

### A3 Random Gate

```bash
RESULT_ROOT=results_ablation/a3_random_gate \
VLA_J_GATC=1 \
VLA_GATE_MODE=random \
bash examples/LIBERO/eval_libero.sh
```

### A4 J-GATC w/o Warm-start

```bash
RESULT_ROOT=results_ablation/a4_no_warmstart \
VLA_J_GATC=1 \
VLA_NO_WARMSTART=1 \
bash examples/LIBERO/eval_libero.sh
```

### A5 J-GATC Fixed Stride

```bash
RESULT_ROOT=results_ablation/a5_fixed_stride \
VLA_J_GATC=1 \
VLA_FIXED_STRIDE=1 \
bash examples/LIBERO/eval_libero.sh
```

### A6 Fixed Fast + JEPA Overhead

```bash
RESULT_ROOT=results_ablation/a6_fixed_fast_jepa \
VLA_J_GATC=1 \
VLA_GATE_MODE=fixed_fast \
VLA_NO_WARMSTART=1 \
bash examples/LIBERO/eval_libero.sh
```

---

## 7. 结果目录结构

每个实验的结果会写到：

```text
results_ablation/<实验名>/<task_suite>/LIBERO_checkpoints_VLA-JEPA-LIBERO.pt/
```

其中主要文件：

```text
eval.log      评估日志，包含成功率、episode 信息、J-GATC 档位信息
server.log    模型服务日志
```

---

## 8. 指标提取

### 8.1 成功率

```bash
grep -h "Total success rate:" results_ablation/<实验名>/*/*/eval.log
```

也可以查看每个 suite 的成功率：

```bash
for f in results_ablation/<实验名>/*/*/eval.log; do
  echo "$f"
  grep "Total success rate:" "$f" | tail -1
done
```

### 8.2 J-GATC 档位与 flow steps

J-GATC 相关实验的 `eval.log` 中会记录：

```text
J-GATC wm_error=... mode=... num_flow_steps=... stride=...
```

统计平均 flow steps：

```bash
grep -h "J-GATC wm_error" results_ablation/<实验名>/*/*/eval.log \
  | sed -n 's/.*num_flow_steps=\([0-9]*\).*/\1/p' \
  | awk '{s+=$1; n++} END {if(n>0) print "avg_flow_steps=", s/n, "count=", n}'
```

统计不同档位比例：

```bash
grep -h "J-GATC wm_error" results_ablation/<实验名>/*/*/eval.log \
  | sed -n 's/.*mode=\([a-z]*\).*/\1/p' \
  | sort | uniq -c
```

### 8.3 运行时间

最简单的方式是在命令外包一层 `time`：

```bash
time bash examples/LIBERO/eval_libero.sh
```

正式报告中建议记录每个实验的总墙钟时间，以及平均每个 episode 的耗时。

---

## 9. 结果记录模板

| 实验 | 成功率 | 平均 flow steps | 平均 stride | 运行时间 | 备注 |
|---|---:|---:|---:|---:|---|
| A0 Original |  | 4 | 7 |  |  |
| A1 Fixed Fast |  | 2 | 7 |  |  |
| A2 J-GATC Full |  |  |  |  |  |
| A3 Random Gate |  |  |  |  |  |
| A4 No Warm-start |  |  |  |  |  |
| A5 Fixed Stride |  | 7 |  |  |  |
| A6 Fixed Fast + JEPA |  | 2 | 7 |  |  |

---

## 10. 结果判据

### 10.1 验证 JEPA 误差是否有效

比较：

- A2 J-GATC Full
- A3 Random Gate

如果 A2 成功率明显高于 A3，或者在相近成功率下计算量更低，说明 `wm_error` 不是随机噪声，而是有效的执行风险信号。

### 10.2 验证自适应计算是否优于固定计算

比较：

- A0 Original
- A1 Fixed Fast
- A2 J-GATC Full

理想结果：

- A1 成功率低于 A0，说明固定减少计算会掉点；
- A2 成功率接近或高于 A0，但平均 flow steps / policy 调用次数更少。

### 10.3 验证 warm-start 的贡献

比较：

- A2 J-GATC Full
- A4 No Warm-start

如果 A2 成功率更高或平均 flow steps 更低，说明复用上一轮动作 chunk 有助于稳定执行。

### 10.4 验证自适应 stride 的贡献

比较：

- A2 J-GATC Full
- A5 Fixed Stride

如果 A2 在扰动或长程任务上更好，说明高误差时提高重规划频率有效。

### 10.5 排除 JEPA 前向开销影响

比较：

- A1 Fixed Fast
- A6 Fixed Fast + JEPA Overhead

如果二者成功率接近，说明 JEPA 前向本身不显著改变动作分布；差异主要来自门控调度。

---

## 11. 推荐使用顺序

如果时间有限，按以下顺序执行：

1. pilot：确认脚本和日志正常；
2. A0：原版基线；
3. A1：固定快速版；
4. A2：完整 J-GATC；
5. A3：随机门控；
6. A4 / A5 / A6：组件级消融。

最少必须完成 A0、A1、A2、A3 四组，才能支撑“JEPA 误差有效 + 自适应计算有效”的核心结论。
