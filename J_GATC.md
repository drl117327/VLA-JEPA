# J-GATC：基于潜在世界模型置信度的 VLA 训练无关自适应推理方法

## 0. 一句话概括

我们在 **VLA-JEPA** 上提出一种 training-free 的推理方法 **J-GATC（JEPA-Gated Adaptive Test-Time Compute）**：  
把原方法里**只在训练阶段使用、推理阶段被丢弃的 V-JEPA 潜在世界模型**重新引入推理回路，用它的预测误差判断机器人当前执行是否偏离预期，再动态决定动作 chunk 执行多长、flow-matching 走多少步、是否复用上一轮动作轨迹。

> 不微调、不剪枝、不量化、不更新任何权重；只改变推理时的计算调度。

---

## 1. 我们要解决什么问题？

### 1.1 核心问题

VLA-JEPA 已经有很强的视觉-语言-动作建模能力，但它的推理阶段存在三个明显问题：

1. **训练好的 latent world model 在推理时被完全浪费**  
   VLA-JEPA 在训练时用 V-JEPA2 预测未来 latent，并用 L1 loss 约束预测器。但在 `predict_action()` 里，模型只使用 Qwen3-VL 输出的 `embodied_action` token 和 flow-matching action head 生成动作，**V-JEPA encoder / predictor 全程不参与推理**。

2. **推理计算是固定的，不随任务难度变化**  
   原方法固定使用 4 步 flow-matching Euler 采样，并固定生成 7 步 action chunk 后开环执行。  
   这意味着：
   - 简单、稳定阶段浪费计算；
   - 扰动、遮挡、接触突变等困难阶段反应太慢；
   - 无法根据当前执行状态重新分配推理资源。

3. **传统压缩/加速方法容易破坏成功率**  
   剪枝、量化、跳过层、删视觉 token 等方法虽然能提速，但课程设计文档中提到，VLA 对这类改动非常敏感，朴素剪枝甚至会让 OpenVLA 成功率从 85.2% 掉到 0%。  
   因此我们希望找到一种**不改模型权重、不剪结构、但能加速并稳定执行**的方法。

### 1.2 问题定义

我们要解决的问题可以正式表述为：

> 给定一个已经训练好的 VLA-JEPA 模型，如何在**不更新任何参数、不剪枝、不新增可学习模块**的前提下，利用其内部已训练的 latent world model，在推理时估计执行状态的可靠性，并据此自适应分配 action generation 的计算量，从而在成功率不下降的前提下提升推理效率和执行稳定性？

---

## 2. 为什么选择 VLA-JEPA？

VLA-JEPA 的结构由三部分组成：

1. **Qwen3-VL-2B**：编码图像和语言指令，输出动作相关 hidden states；
2. **Flow-matching DiT action head**：从 embodied action token 生成连续动作 chunk；
3. **V-JEPA2 + action-conditioned predictor**：训练时预测未来 latent，作为世界模型辅助目标。

它的关键特点是：

- 世界模型已经训练好；
- 世界模型、Qwen、action head 都在同一个 checkpoint 里；
- 但推理时世界模型没有闭合到 action 生成回路中。

这给了我们一个很自然的切入点：

> 不重新训练世界模型，而是把它从“训练辅助损失”变成“推理时置信度信号”。

---

## 3. 方法：J-GATC

### 3.1 总体框架

![J-GATC framework](assets/J_GATC_framework.png)

图中：

- **蓝色**：原始 VLA-JEPA 推理路径，保持不变；
- **青色**：新增的 V-JEPA latent world-model 信号；
- **橙色**：J-GATC 新增的自适应控制路径。

---

### 3.2 推理时 latent forecast

在每个控制周期，模型除了取 `<|embodied_action|>` token，还取出训练时用于世界模型预测的 `<|action_*|>` 特殊 token hidden states。

设：

- 当前滚动历史图像窗口为 \(x_{t-T+1:t}\)；
- V-JEPA encoder 为 \(E_{\text{VJ}}\)；
- action-conditioned JEPA predictor 为 \(P_{\text{JEPA}}\)；
- Qwen 输出的 action placeholder hidden states 为 \(h^{a}_t\)。

先编码历史视频 latent：

\[
z_t = E_{\text{VJ}}(x_{t-T+1:t})
\]

把它拆成 context latent 和当前/下一时刻观测 latent，然后让 predictor 预测下一步 latent：

\[
\hat{z}_{t+1} = P_{\text{JEPA}}(z_{t:T-1}, h^{a}_t)
\]

这里没有任何梯度更新，也没有新训练模块，只是把训练时已有的 predictor 前向路径在推理时重新执行。

---

### 3.3 用预测误差构造置信度

到了下一个控制周期，真实的新观测到来后，我们用同一个 V-JEPA encoder 得到真实 latent \(z_{t+1}\)，然后比较上一轮的预测和当前真实观测：

\[
e_t = \left\lVert \hat{z}_{t+1} - z_{t+1} \right\rVert_1
\]

再做指数滑动平均，得到平滑后的执行置信信号：

\[
c_t = \beta c_{t-1} + (1-\beta)e_t
\]

解释：

- \(e_t\) 小：世界模型预测的下一步和真实观测一致，说明当前执行轨迹符合训练分布；
- \(e_t\) 大：预测失配，说明机器人可能遇到扰动、接触突变或任务状态偏移。

注意：这里的 \(e_t\) 不是对连续动作的精确 reward，而是一个**分布偏移/执行可靠性信号**。这一点很重要，因为训练时 predictor 的条件是 Qwen 的 action placeholder hidden states，而不是 action head 输出的连续动作。

---

### 3.4 自适应计算调度

我们用运行时分位数把 \(c_t\) 分成三档，不需要人工训练阈值：

\[
q_{\text{low}} = Q_{30\%}(c), \quad q_{\text{high}} = Q_{70\%}(c)
\]

| 状态 | 条件 | chunk stride | flow steps | warm-start | 含义 |
|---|---|---:|---:|---|---|
| 低误差 | \(c_t \le q_{\text{low}}\) | 7 | 2 | 是 | 轨迹稳定，少算 |
| 中误差 | 中间区间 | 4 | 3 | 适度 | 正常执行，中等计算 |
| 高误差 | \(c_t \ge q_{\text{high}}\) | 2 | 4 | 否 | 可能偏离，密集重规划 |

其中：

- **chunk stride**：多少步之后重新调用 VLA policy；
- **flow steps**：flow-matching ODE 的 Euler 步数；
- **warm-start**：用上一轮 chunk 左移一格作为当前 denoising 起点。

---

### 3.5 Flow trajectory warm-start

原方法每次采样都从高斯噪声开始：

\[
x_0 \sim \mathcal{N}(0, I)
\]

J-GATC 在误差低时复用上一轮动作 chunk \(\tilde{A}_{t-1}\)。设偏移后的 chunk 为：

\[
\tilde{A}_{t-1}^{(+1)} = \text{shift}(\tilde{A}_{t-1})
\]

从一个非零时间 \(t_0\) 开始：

\[
x_{t_0} = (1-t_0)\epsilon + t_0 \tilde{A}_{t-1}^{(+1)}
\]

然后从 \(t_0\) 积分到 1，步数减少为 \(N=2\)。  
这样既保留了 flow-matching 的随机性，又利用连续控制步之间的平滑性。

---

## 4. 与原方法的区别

| 维度 | 原 VLA-JEPA | J-GATC |
|---|---|---|
| V-JEPA 使用阶段 | 仅训练时计算辅助 loss | 推理时作为置信度信号 |
| 推理计算 | 固定 4 步 flow | 2 / 3 / 4 步自适应 |
| action chunk | 固定 7 步开环 | 7 / 4 / 2 步自适应重规划 |
| 初始噪声 | 每次独立随机采样 | 稳定时复用上一 chunk warm-start |
| 世界模型与动作生成关系 | 断开 | 通过置信度闭合 |
| 是否训练 | 原模型需要训练 | 本方法阶段不训练 |
| 是否剪枝 | 否 | 否 |
| 是否改权重 | 否 | 否 |

核心创新不是“删掉模型的一部分”，而是：

> **让模型根据自己预测未来的准确性，决定当前该花多少计算。**

---

## 5. 实现对应关系

| 功能 | 文件 |
|---|---|
| J-GATC 开关、JEPA forecast / error 计算 | `starVLA/model/framework/VLA_JEPA.py` |
| 可变 flow steps、warm-start sampler | `starVLA/model/modules/action_model/GR00T_ActionHeader.py` |
| 服务端图片转换与 reset 清缓存 | `deployment/model_server/tools/websocket_policy_server.py` |
| server 启动参数 `--use_j_gatc` | `deployment/model_server/server_policy.py` |
| LIBERO 自适应 stride / NFE | `examples/LIBERO/model2libero_interface.py` |
| LIBERO 一键四任务 | `examples/LIBERO/eval_libero.sh` |
| LIBERO-Plus 一键七扰动、ours 输出目录 | `examples/LIBERO-Plus/eval_libero_plus.sh` |
| SimplerEnv 自适应 NFE | `examples/SimplerEnv/eval_files/model2simpler_interface.py` |

---

## 6. 如何运行

### 6.1 原版 VLA-JEPA

```bash
cd /workspace/VLA-JEPA
bash examples/LIBERO/eval_libero.sh
```

### 6.2 我们的 J-GATC：LIBERO 四个任务一次跑完

```bash
cd /workspace/VLA-JEPA
VLA_J_GATC=1 bash examples/LIBERO/eval_libero.sh
```

### 6.3 我们的 J-GATC：LIBERO-Plus 七个扰动一次跑完

```bash
cd /workspace/VLA-JEPA
bash examples/LIBERO-Plus/eval_libero_plus.sh
```

LIBERO-Plus 脚本默认开启 J-GATC，并输出到：

```bash
result_liberoplus_ours/
```

如需跑 baseline：

```bash
VLA_J_GATC=0 bash examples/LIBERO-Plus/eval_libero_plus.sh
```

---

## 7. 实验设计

### 7.1 数据集

- LIBERO：`libero_goal`, `libero_object`, `libero_spatial`, `libero_10`
- LIBERO-Plus：7 个扰动维度
- SimplerEnv：可选

### 7.2 Baselines

1. 原版 VLA-JEPA，stride=7，flow=4；
2. 固定快速版，stride=7，flow=2；
3. 随机 gate，相同平均计算预算；
4. J-GATC；
5. Oracle gate，作为理论上界。

### 7.3 指标

- 成功率；
- 平均 flow NFE；
- 平均 policy 调用次数；
- 控制频率 Hz；
- GPU 显存；
- `wm_error` 在成功/失败轨迹上的区分度。

### 7.4 关键验证

需要证明两件事：

1. **JEPA latent prediction error 能预测执行风险**  
   成功轨迹中 `wm_error` 应保持在低水平；失败或扰动轨迹中，失败前 `wm_error` 应明显上升。

2. **自适应计算比固定计算更优**  
   在相同平均计算预算下，J-GATC 的成功率应高于固定 2-step 或随机 gate；在相同或更高成功率下，应减少平均 NFE / policy 调用次数。

---

## 8. 局限与边界

1. **JEPA 误差不是动作价值函数**  
   它衡量的是 latent dynamics 的预测失配，不直接表示某个 action chunk 的 reward 或 Q 值。

2. **JEPA 分支会带来额外计算**  
   因此必须用减少的 flow steps 和 policy 调用次数抵消开销。实验中应同时报告成功率和 Hz。

3. **阈值是运行时统计量**  
   分位数依赖最近若干次误差。若环境突变过强，阈值需要一小段自适应时间。

4. **不直接做 action-conditioned planning**  
   因为训练时 predictor 的条件是 Qwen action tokens，而不是 action head 输出的连续动作。若要把 predictor 当作 action scorer，需要额外对齐模块，那就不属于 training-free。

---

## 9. 总结

J-GATC 的本质贡献是：

> 把 VLA-JEPA 中训练好的 latent world model，从“训练辅助目标”转化为“推理时闭环控制器”。

它在不改变模型权重、不剪枝、不蒸馏的前提下，实现了：

1. 世界模型参与推理决策；
2. 动作 chunk 长度自适应；
3. flow denoising 步数自适应；
4. 稳定阶段复用上一轮轨迹；
5. 风险阶段提高重规划和去噪精度。

因此，该课题同时对应课程设计文档中的：

- **VLA 推理加速与部署**；
- **frozen-feature world model / latent planning**；
- **机器人失败检测与闭环重规划**。
