# J-GATC 代码说明与复现指南

本文档说明 **J-GATC（JEPA-Gated Adaptive Test-Time Compute）** 在 VLA-JEPA 上的代码组织、
环境准备、评测复现命令与主要文件功能。本仓库只包含代码与文档，不包含模型权重、
LIBERO/LIBERO-plus 仿真环境资产和评测运行日志/视频。

## 1. 代码仓库

- 代码仓库：<https://github.com/drl117327/VLA-JEPA>
- 上游项目：<https://github.com/ginwind/VLA-JEPA>（Apache-2.0；本仓库在其基础上加入 J-GATC 推理方法与消融脚本）
- 方法说明：`J_GATC.md`
- 消融实验设计与运行说明：`../J_GATC_ablation_experiment.md`（亦见本文第 4 节）
- 消融实验结果：`J_GATC_ablation_results.md`

## 2. 目录结构

```text
VLA-JEPA/
├── J_GATC.md                       # J-GATC 方法说明（动机、公式、实现对应关系）
├── J_GATC_REPRODUCE.md             # 本文件：代码说明与复现命令
├── J_GATC_ablation_results.md      # LIBERO 消融实验结果汇总
├── README.md                       # VLA-JEPA 原始 README（环境、训练、评测）
├── LICENSE / THIRD_PARTY_NOTICES.md
├── pyproject.toml / requirements.txt
├── assets/                         # 方法框架图等
├── deployment/
│   └── model_server/
│       ├── server_policy.py        # 模型服务入口：--use_j_gatc 开启 J-GATC
│       └── tools/
│           ├── websocket_policy_server.py   # websocket 推理服务（infer/reset/ping）
│           ├── websocket_policy_client.py   # websocket 客户端
│           ├── image_tools.py               # 图像序列化工具
│           └── msgpack_numpy.py             # msgpack + numpy 编解码
├── examples/
│   ├── LIBERO/
│   │   ├── eval_libero.py          # LIBERO 评测主循环（仿真客户端）
│   │   ├── model2libero_interface.py  # J-GATC 客户端控制器（门控/stride/flow/warm-start）
│   │   ├── eval_libero.sh          # 一键评测脚本（起 server + 跑 client）
│   │   └── modality.json
│   ├── LIBERO-Plus/                # LIBERO-Plus 评测脚本
│   └── SimplerEnv/                 # SimplerEnv 评测/训练相关文件
├── scripts/
│   ├── configs/                    # 训练 YAML（预训练 / LIBERO 微调）
│   ├── run_vlajepa_libero_ft.sh    # LIBERO 微调训练脚本
│   ├── vlajepa_pretrain.sh         # 预训练脚本
│   └── benchmark_j_gatc_speed.py   # J-GATC 速度测试脚本
└── starVLA/
    ├── config/                     # 训练配置模板（deepspeed / yaml）
    ├── dataloader/                 # 数据加载（LeRobot / GR00T 格式）
    ├── training/                   # 训练入口与工具
    └── model/
        ├── framework/
        │   ├── VLA_JEPA.py         # 核心框架：Qwen3-VL + DiT action head + V-JEPA2 世界模型
        │   ├── base_framework.py   # from_pretrained：加载 config 与权重
        │   └── share_tools.py      # config.json/yaml 与 norm_stats 读取
        └── modules/
            ├── vlm/QWen3.py        # Qwen3-VL 封装与 prompt 构造
            ├── action_model/
            │   ├── GR00T_ActionHeader.py   # FlowmatchingActionHead（变步数 + warm-start）
            │   └── flow_matching_head/     # DiT / action encoder
            └── world_model/
                ├── vj2_predictor.py        # VisionTransformerPredictorAC（action-conditioned）
                ├── vj2_modules.py          # ACBlock、action attention mask
                └── vj2_tensors.py
```

> 注：`LIBERO/` 与 `LIBERO-plus/` 为独立第三方仓库（含大量场景资产），未包含在本仓库中，
> 请按第 3 节单独克隆，放到与 `examples/` 同级的位置（`eval_libero.sh` 默认使用
> `/workspace/VLA-JEPA/LIBERO`，可通过软链或修改 `LIBERO_HOME` 适配）。
> 模型权重（Qwen3-VL-2B-Instruct、vjepa2-vitl-fpc64-256、VLA-JEPA-LIBERO.pt 等）
> 与评测输出（`results_drl*/`、`result_liberoplus_*/`、`results_ablation/`、`logs/`）
> 同样不在本仓库中。

## 3. 环境准备

```bash
git clone https://github.com/drl117327/VLA-JEPA
cd VLA-JEPA

conda create -n VLA_JEPA python=3.10 -y
conda activate VLA_JEPA

# 推理/评测所需依赖（torch 建议 2.6.0+cu124，torchvision 0.21.0+cu124）
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
pip install transformers==4.57.0 accelerate==1.5.2 qwen-vl-utils timm diffusers \
            omegaconf safetensors websockets websocket-client msgpack rich \
            numpy==1.26.4 opencv-python-headless==4.10.0.84
pip install -e .

# 仿真环境（另一个 conda 环境，避免 numpy/torch 版本冲突）
conda create -n libero python=3.10 -y
conda activate libero
pip install robosuite==1.4.0 mujoco==2.3.7 bddl==1.0.1 gym==0.25.2 tyro websockets msgpack imageio opencv-python==4.6.0.66
# 克隆并安装 LIBERO（以及可选的 LIBERO-plus）
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git LIBERO
pip install -e LIBERO
```

模型权重目录结构（默认路径通过 `/workspace/checkpoints` 访问）：

```text
/workspace/checkpoints/
├── Qwen3-VL-2B-Instruct/                          # Qwen3-VL-2B 权重
├── vjepa2-vitl-fpc64-256/                         # 冻结 V-JEPA2 ViT-L encoder
└── VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt # VLA-JEPA LIBERO checkpoint（含 predictor）
```

`eval_libero.sh` 中默认路径为 `/workspace/VLA-JEPA` 与 `/workspace/checkpoints`，
可在服务器上建立软链（`ln -s <repo> /workspace/VLA-JEPA`，`ln -s <weights> /workspace/checkpoints`），
或直接修改脚本里的 `LIBERO_HOME`、`your_ckpt`、`sim_python`、`vla_python`。

## 4. 复现命令

所有命令在仓库根目录执行，注意力实现使用 `VLA_ATTN_IMPLEMENTATION=sdpa`（若 flash-attn 可用可改为
`flash_attention_2`）。

### 4.1 Pilot（先确认流程正常）

```bash
LIBERO_TASKS="libero_10" \
NUM_TRIALS_PER_TASK=5 \
RESULT_ROOT=results_ablation/pilot \
VLA_J_GATC=1 \
bash examples/LIBERO/eval_libero.sh
```

### 4.2 完整消融实验（4 个 suite × 50 trials/任务）

```bash
export LIBERO_TASKS="libero_spatial|libero_object|libero_goal|libero_10"
export NUM_TRIALS_PER_TASK=50

# A0 Original VLA-JEPA（stride=7, flow=4, 无 J-GATC）
RESULT_ROOT=results_ablation/a0_original VLA_J_GATC=0 \
bash examples/LIBERO/eval_libero.sh

# A1 Fixed Fast（stride=7, flow=2）
RESULT_ROOT=results_ablation/a1_fixed_fast VLA_J_GATC=0 VLA_FLOW_STEPS=2 \
bash examples/LIBERO/eval_libero.sh

# A2 J-GATC Full（自适应 stride/flow + warm-start）
RESULT_ROOT=results_ablation/a2_jgatc VLA_J_GATC=1 \
bash examples/LIBERO/eval_libero.sh

# A3 Random Gate（保留 JEPA 前向，随机档位）
RESULT_ROOT=results_ablation/a3_random_gate VLA_J_GATC=1 VLA_GATE_MODE=random \
bash examples/LIBERO/eval_libero.sh

# A4 J-GATC w/o Warm-start
RESULT_ROOT=results_ablation/a4_no_warmstart VLA_J_GATC=1 VLA_NO_WARMSTART=1 \
bash examples/LIBERO/eval_libero.sh

# A5 J-GATC Fixed Stride（stride 固定为 7，flow 仍自适应）
RESULT_ROOT=results_ablation/a5_fixed_stride VLA_J_GATC=1 VLA_FIXED_STRIDE=1 \
bash examples/LIBERO/eval_libero.sh

# A6 Fixed Fast + JEPA Overhead（固定 stride=7, flow=2，但保留 JEPA 前向）
RESULT_ROOT=results_ablation/a6_fixed_fast_jepa VLA_J_GATC=1 \
VLA_GATE_MODE=fixed_fast VLA_NO_WARMSTART=1 \
bash examples/LIBERO/eval_libero.sh
```

多卡并行时：不同实验/任务设置 `CUDA_VISIBLE_DEVICES`、`LIBERO_TASKS=<单个suite>` 与
`BASE_PORT=<不同端口段>`，并把 `RESULT_ROOT` 指向同一实验目录即可（结果按
`<RESULT_ROOT>/<task_suite>/LIBERO_checkpoints_VLA-JEPA-LIBERO.pt/{eval.log,server.log}` 存放）。

### 4.3 指标提取

```bash
# 各 suite / 总成功率
for f in results_ablation/<实验名>/*/*/eval.log; do
  echo "$f"; grep "Total success rate:" "$f" | tail -1
done

# J-GATC 平均 flow steps
grep -h "J-GATC wm_error" results_ablation/<实验名>/*/*/eval.log \
  | sed -n 's/.*num_flow_steps=\([0-9]*\).*/\1/p' \
  | awk '{s+=$1; n++} END {if(n>0) print "avg_flow_steps=", s/n, "count=", n}'

# 档位分布
grep -h "J-GATC wm_error" results_ablation/<实验名>/*/*/eval.log \
  | sed -n 's/.*mode=\([a-z]*\).*/\1/p' | sort | uniq -c
```

## 5. 主要文件说明

| 文件 | 功能说明 |
|---|---|
| `starVLA/model/framework/VLA_JEPA.py` | VLA-JEPA 核心框架：Qwen3-VL 编码、DiT flow-matching action head、V-JEPA2 世界模型；J-GATC 分支 `_build_wm_features()`（滚动历史图像 V-JEPA2 编码与多视角融合）和 `_compute_wm_error()`（预测 latent 误差 `wm_error`），`predict_action()` 推理入口，`reset_wm_state()` 清空预测缓存。 |
| `starVLA/model/modules/action_model/GR00T_ActionHeader.py` | Flow-matching action head：`predict_action()` 支持可变 Euler 步数 `num_steps`、积分起点 `t0` 及上一轮动作 chunk 左移插值的 warm-start。 |
| `starVLA/model/modules/world_model/vj2_predictor.py` | `VisionTransformerPredictorAC`：action-conditioned V-JEPA predictor，以历史 latent 与 Qwen action token hidden states 为条件预测下一步 latent。 |
| `starVLA/model/modules/vlm/QWen3.py` | Qwen3-VL 封装：加载本地 `Qwen3-VL-2B-Instruct`，构造图文 prompt 与 `<|action_i|>` / `<|embodied_action|>` 特殊 token，支持 `VLA_ATTN_IMPLEMENTATION` 选择注意力实现。 |
| `examples/LIBERO/model2libero_interface.py` | `M1Inference` 客户端：维护 2 视角 × 8 帧图像历史；`_update_gatc_policy()` 根据 `wm_error` 运行时分位数选择 low/mid/high 档位并设置 stride（7/4/2）、flow steps（2/3/4）与 warm-start `t0`（0.15/0.08/0.0）；`step()` 负责按 stride 触发重规划并执行动作 chunk。 |
| `examples/LIBERO/eval_libero.py` | LIBERO 评测入口：加载任务 suite 与初始状态，逐 episode 调用 `model.reset()` / `model.step()`，统计成功率并保存 rollout 视频。 |
| `examples/LIBERO/eval_libero.sh` | 一键评测脚本：按 `LIBERO_TASKS` 串行起模型服务并运行评测，支持 `RESULT_ROOT`、`NUM_TRIALS_PER_TASK`、`BASE_PORT`、`VLA_J_GATC` 等环境变量。 |
| `deployment/model_server/server_policy.py` | 模型服务进程：加载 VLA-JEPA checkpoint（bf16），`--use_j_gatc` 调用 `vla.enable_j_gatc(True)`，启动 websocket 服务。 |
| `deployment/model_server/tools/websocket_policy_server.py` | websocket 推理服务：路由 `infer` / `reset` / `ping`；`reset` 调用 `reset_wm_state()` 清空跨 episode 缓存；转发 payload 到 `predict_action()`。 |
| `scripts/benchmark_j_gatc_speed.py` | J-GATC 推理速度基准脚本。 |
| `scripts/run_vlajepa_libero_ft.sh` / `scripts/configs/` | LIBERO 微调训练脚本与 YAML 配置（本工作消融实验只改推理调度，不涉及训练）。 |

### 5.1 环境变量开关（本次新增/已有）

| 环境变量 | 作用 |
|---|---|
| `VLA_J_GATC=0/1` | 是否启用 J-GATC（同时控制 server 与 client） |
| `VLA_FLOW_STEPS=2` | 仅在 `VLA_J_GATC=0` 时生效，固定 flow steps |
| `VLA_GATE_MODE=jepa/random/fixed_fast/fixed_mid/fixed_slow` | 门控模式，仅在 `VLA_J_GATC=1` 时生效；`random` 按 30/40/30 档位预算随机抽取，`fixed_*` 固定档位但仍计算 JEPA 前向 |
| `VLA_NO_WARMSTART=1` | 关闭 warm-start（`t0=0`，不发送 `prev_chunk`） |
| `VLA_FIXED_STRIDE=1` | 固定 stride 为 action chunk size（7），flow steps 仍自适应 |
| `NUM_TRIALS_PER_TASK` | 覆盖每个任务运行的 episode 数（默认 50） |
| `LIBERO_TASKS` | 用 `\|` 分隔要运行的 task suite（默认 `libero_spatial\|libero_10`） |
| `RESULT_ROOT` | 结果输出根目录 |
| `BASE_PORT` | server 起始端口（默认 15082，脚本内按 suite 序号递增） |
| `VLA_ATTN_IMPLEMENTATION` | 注意力实现，建议 `sdpa`（flash-attn 可用时为 `flash_attention_2`） |

> 相对上游 VLA-JEPA 的主要代码改动集中在：`VLA_JEPA.py`、`GR00T_ActionHeader.py`、
> `websocket_policy_server.py`、`server_policy.py`、`examples/LIBERO/model2libero_interface.py`、
> `examples/LIBERO/eval_libero.sh`。其中 `VLA_GATE_MODE`、`VLA_NO_WARMSTART`、
> `VLA_FIXED_STRIDE`、`NUM_TRIALS_PER_TASK`、`BASE_PORT` 为消融实验补充的开关。

## 6. 引用

如果使用本仓库代码，请同时引用上游 VLA-JEPA：

```bibtex
@article{vlajepa,
  title={VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model},
  author={VLA-JEPA Team},
  journal={arXiv preprint arXiv:2602.10098},
  year={2026}
}
```
