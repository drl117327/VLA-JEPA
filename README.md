<h3 align="center" style="font-size:48px; font-weight:bold; color:#9C276A; margin: 0;">
  <a href="https://arxiv.org/abs/2602.10098" style="color:#9C276A; text-decoration: none;">
    VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model
  </a>
</h3>

<div align="center">
<p>
  <a href="https://arxiv.org/abs/2602.10098">
    <img src="https://img.shields.io/badge/Paper-PDF-orange.svg" alt="Paper PDF">
  </a>
  <a href="https://ginwind.github.io/VLA-JEPA/">
    <img src="https://img.shields.io/badge/Project-Page-Green.svg" alt="Project Page">
  </a>
  <a href="https://huggingface.co/ginwind/VLA-JEPA">
    <img src="https://img.shields.io/badge/🤗-Hugging_Face-yellow.svg" alt="Hugging Face">
  </a>
  <a href="./LICENSE">
    <img src="https://img.shields.io/badge/Code%20License-Apache_2.0-green.svg" alt="Code License">
  </a>
</p>
<p align="center">
  ⭐ If our project helps you, please give us a star on GitHub to support us!
</p>
</div>

<div align="center">
  <img src="assets/VLA-JEPA.png" width="90%" alt="VLA-JEPA overview" />
</div>

<a id="j-gatc"></a>
## J-GATC：代码说明与复现

本仓库在 VLA-JEPA 基础上加入了 **J-GATC（JEPA-Gated Adaptive Test-Time Compute）**：
在推理阶段重新启用原本只用于训练辅助损失的冻结 V-JEPA2 世界模型，
用 latent 预测误差 `wm_error` 的运行时分位数把当前状态分为 low / mid / high 三档，
自适应决定 action chunk stride、flow-matching 去噪步数与 warm-start；
不微调、不剪枝、不量化，不修改任何权重。

### 代码仓库

- 代码仓库：<https://github.com/drl117327/VLA-JEPA>
- 上游项目：<https://github.com/ginwind/VLA-JEPA>（Apache-2.0）
- 方法说明：[J_GATC.md](J_GATC.md)
- 详细复现指南：[J_GATC_REPRODUCE.md](J_GATC_REPRODUCE.md)
- 消融实验设计：[J_GATC_ablation_experiment.md](J_GATC_ablation_experiment.md)
- 消融实验结果：[J_GATC_ablation_results.md](J_GATC_ablation_results.md)
- 代码结构与可调参数（LaTeX）：[docs/J_GATC_code_structure.tex](docs/J_GATC_code_structure.tex)

> 本仓库只包含代码与文档，不包含模型权重、LIBERO/LIBERO-plus 场景资产以及评测日志/视频。

### 目录结构

```text
VLA-JEPA/
├── J_GATC.md                         # J-GATC 方法说明
├── J_GATC_REPRODUCE.md               # 详细代码说明与复现指南
├── J_GATC_ablation_experiment.md     # 消融实验设计与运行说明
├── J_GATC_ablation_results.md        # LIBERO 消融实验结果
├── docs/J_GATC_code_structure.tex    # 代码结构 / JEPA 可调参数（LaTeX）
├── assets/                           # 框架图等资源
├── deployment/model_server/
│   ├── server_policy.py              # 模型服务入口（--use_j_gatc 开启 J-GATC）
│   └── tools/                        # websocket 服务/客户端、图像与 msgpack 工具
├── examples/
│   ├── LIBERO/
│   │   ├── eval_libero.py            # LIBERO 评测主循环
│   │   ├── model2libero_interface.py # J-GATC 客户端控制器（门控/stride/flow/warm-start）
│   │   └── eval_libero.sh            # 一键评测脚本（起 server + 跑 client）
│   ├── LIBERO-Plus/                  # LIBERO-Plus 评测脚本
│   └── SimplerEnv/                   # SimplerEnv 评测/训练文件
├── scripts/                          # 训练脚本、YAML 配置、J-GATC 速度测试
└── starVLA/
    ├── model/framework/VLA_JEPA.py   # 核心框架（Qwen3-VL + DiT action head + V-JEPA2）
    ├── model/modules/action_model/GR00T_ActionHeader.py  # 变步数 flow matching + warm-start
    ├── model/modules/world_model/vj2_predictor.py        # action-conditioned V-JEPA predictor
    ├── model/modules/vlm/QWen3.py    # Qwen3-VL 封装
    ├── dataloader/                   # 数据加载
    └── training/                     # 训练入口与工具
```

### 复现命令

环境准备与权重目录说明见 [J_GATC_REPRODUCE.md](J_GATC_REPRODUCE.md)，上游完整训练/评测说明见下文
[Environment Setup](#environment-setup) 与 [Evaluation](#evaluation)。
`eval_libero.sh` 默认使用 `/workspace/VLA-JEPA` 与 `/workspace/checkpoints`，
请按实际路径建立软链或修改脚本中的 `LIBERO_HOME`、`your_ckpt`、`sim_python`、`vla_python`。

先跑 pilot 确认流程正常：

```bash
LIBERO_TASKS="libero_10" \
NUM_TRIALS_PER_TASK=5 \
RESULT_ROOT=results_ablation/pilot \
VLA_J_GATC=1 \
bash examples/LIBERO/eval_libero.sh
```

完整消融实验（四个 suite × 50 trials/任务）：

```bash
export LIBERO_TASKS="libero_spatial|libero_object|libero_goal|libero_10"
export NUM_TRIALS_PER_TASK=50
export VLA_ATTN_IMPLEMENTATION=sdpa

# A0 Original VLA-JEPA
RESULT_ROOT=results_ablation/a0_original VLA_J_GATC=0 \
bash examples/LIBERO/eval_libero.sh

# A1 Fixed Fast（flow=2）
RESULT_ROOT=results_ablation/a1_fixed_fast VLA_J_GATC=0 VLA_FLOW_STEPS=2 \
bash examples/LIBERO/eval_libero.sh

# A2 J-GATC Full
RESULT_ROOT=results_ablation/a2_jgatc VLA_J_GATC=1 \
bash examples/LIBERO/eval_libero.sh

# A3 Random Gate
RESULT_ROOT=results_ablation/a3_random_gate VLA_J_GATC=1 VLA_GATE_MODE=random \
bash examples/LIBERO/eval_libero.sh

# A4 J-GATC w/o Warm-start
RESULT_ROOT=results_ablation/a4_no_warmstart VLA_J_GATC=1 VLA_NO_WARMSTART=1 \
bash examples/LIBERO/eval_libero.sh

# A5 J-GATC Fixed Stride
RESULT_ROOT=results_ablation/a5_fixed_stride VLA_J_GATC=1 VLA_FIXED_STRIDE=1 \
bash examples/LIBERO/eval_libero.sh

# A6 Fixed Fast + JEPA Overhead
RESULT_ROOT=results_ablation/a6_fixed_fast_jepa VLA_J_GATC=1 \
VLA_GATE_MODE=fixed_fast VLA_NO_WARMSTART=1 \
bash examples/LIBERO/eval_libero.sh
```

### 主要文件说明

- `examples/LIBERO/eval_libero.py`：LIBERO 评测入口（加载任务 suite、逐 episode 推理、统计成功率并保存视频）
- `examples/LIBERO/model2libero_interface.py`：J-GATC 客户端控制器（`M1Inference`，维护图像历史、`wm_errors` 分位数门控、自适应 stride / flow steps / warm-start）
- `examples/LIBERO/eval_libero.sh`：一键评测脚本（拉起模型 server 并运行 client，支持 `VLA_J_GATC`、`VLA_GATE_MODE`、`VLA_NO_WARMSTART`、`VLA_FIXED_STRIDE`、`VLA_FLOW_STEPS`、`NUM_TRIALS_PER_TASK`、`LIBERO_TASKS`、`RESULT_ROOT`、`BASE_PORT`）
- `deployment/model_server/server_policy.py`：模型服务入口（加载 checkpoint、bf16、`--use_j_gatc` 启动 J-GATC）
- `deployment/model_server/tools/websocket_policy_server.py`：websocket 推理服务（`infer` / `reset` / `ping`，`reset` 清理跨 episode 预测缓存）
- `starVLA/model/framework/VLA_JEPA.py`：VLA-JEPA 核心框架；`_build_wm_features()` / `_compute_wm_error()` 实现 J-GATC 的 V-JEPA2 latent forecast 与 `wm_error` 计算
- `starVLA/model/modules/action_model/GR00T_ActionHeader.py`：flow-matching action head；`predict_action()` 支持可变 Euler 步数、warm-start 起点 `t0` 与上一 chunk 复用
- `starVLA/model/modules/world_model/vj2_predictor.py`：action-conditioned V-JEPA predictor（`VisionTransformerPredictorAC`）
- `starVLA/model/modules/vlm/QWen3.py`：Qwen3-VL 封装与特殊 token / prompt 构造
- `scripts/benchmark_j_gatc_speed.py`：J-GATC 速度测试脚本

### 消融结果摘要（LIBERO，每实验 2000 episodes）

| 实验 | 设置 | 总成功率 | 平均 flow steps | 平均 stride |
|---|---|---:|---:|---:|
| A0 Original | `VLA_J_GATC=0` | 97.65% | 4 | 7 |
| A1 Fixed Fast | `VLA_J_GATC=0 VLA_FLOW_STEPS=2` | 98.25% | 2 | 7 |
| A2 J-GATC Full | `VLA_J_GATC=1` | 97.70% | 2.91 | 4.48 |
| A3 Random Gate | `VLA_GATE_MODE=random` | 97.85% | 2.98 | 4.34 |
| A4 No Warm-start | `VLA_NO_WARMSTART=1` | 97.70% | 2.91 | 4.47 |
| A5 Fixed Stride | `VLA_FIXED_STRIDE=1` | 98.00% | 2.90 | 7 |
| A6 Fixed Fast + JEPA | `VLA_GATE_MODE=fixed_fast VLA_NO_WARMSTART=1` | 98.05% | 2 | 7 |

分 suite 结果、档位统计与结论分析见 [J_GATC_ablation_results.md](J_GATC_ablation_results.md)。

<a id="table-of-contents"></a>
## Table of Contents
- [Table of Contents](#table-of-contents)
- [J-GATC：代码说明与复现](#j-gatc)
- [🚧 TODO](#todo)
- [⚙️ Environment Setup](#environment-setup)
- [🔥 Training](#training)
  - [0️⃣ Pretrained Model Preparation](#pretrained-model-preparation)
  - [1️⃣ Data Preparation](#data-preparation)
  - [2️⃣ Start Training](#start-training)
  - [3️⃣ Optional: Custom Dataset Training](#optional-custom-dataset-training)
- [📊 Evaluation](#evaluation)
  - [LIBERO](#libero)
  - [LIBERO-Plus](#libero-plus)
  - [SimplerEnv](#simplerenv)
- [⚖️ License](#license)
- [🤝 Acknowledgement](#acknowledgement)
- [📝 Citation](#citation)
  
<a id="todo"></a>
## 🚧 TODO
- [x] Partial training code
- [x] LIBERO evaluation code
- [x] LIBERO-Plus evaluation code
- [x] SimplerEnv evaluation code
- [x] Training codes for custom datasets

<a id="environment-setup"></a>
## ⚙️ Environment Setup

```
git clone https://github.com/ginwind/VLA-JEPA

# Create conda environment
conda create -n VLA_JEPA python=3.10 -y
conda activate VLA_JEPA

# Install requirements
pip install -r requirements.txt

# Install FlashAttention2
pip install flash-attn --no-build-isolation

# Install project
pip install -e .
```

This repository's code is based on the [starVLA](https://github.com/starVLA/starVLA).

<a id="training"></a>
## 🔥 Training

<a id="pretrained-model-preparation"></a>
### 0️⃣ Pretrained Model Preparation
Download the [Qwen3-VL-2B](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct) and the [V-JEPA2 encoder](https://huggingface.co/facebook/vjepa2-vitl-fpc64-256).  

<a id="data-preparation"></a>
### 1️⃣ Data Preparation

Download the following datasets:

- [ssv2](https://huggingface.co/datasets/morpheushoc/something-something-v2)
- [Droid](https://huggingface.co/datasets/IPEC-COMMUNITY/droid_lerobot)
- [LIBERO](https://huggingface.co/collections/IPEC-COMMUNITY/libero-benchmark-dataset)
- [BridgeV2](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot)
- [Fractal](https://huggingface.co/datasets/IPEC-COMMUNITY/fractal20220817_data_lerobot)

For robot datasets, you need to add a `modality.json` file under the `meta/` subdirectory of each LeRobot dataset. The `modality.json` files for LIBERO, BridgeV2, Fractal, and Droid are provided under `./examples` (BridgeV2 and Fractal are under `./examples/SimplerEnv`).

<a id="start-training"></a>
### 2️⃣ Start Training
Depending on whether you are conducting pre-training or post-training, select the appropriate training script and YAML configuration file from the [`/scripts`](./scripts) directory.

Ensure the following configurations are updated in the YAML file:
- `framework.qwenvl.basevlm` and `framework.vj2_model.base_encoder` should be set to the paths of your respective checkpoints.
- Update `datasets.vla_data.data_root_dir`, `datasets.video_data.video_dir`, and `datasets.video_data.text_file` to match the paths of your datasets.

Once the configurations are updated, you can proceed to start the training process.

<a id="optional-custom-dataset-training"></a>
### 3️⃣ Optional: Custom Dataset Training
VLA-JEPA supports training on both robot datasets and human video datasets. You can run custom training by specifying robot data and/or human videos in your configuration.

- **Robot Data:** We support training with datasets in the LeRobot v2.1 format. Convert your custom robot dataset to LeRobot v2.1 first.
  - Define a custom robot dataset config class in [`data_config.py`](./starVLA/dataloader/gr00t_lerobot/data_config.py) (its video-key fields should match the values predefined in `modality.json`; see [`modality.json`](./examples/Droid/modality.json)), and add a mapping from `robot_type` to the config class in `ROBOT_TYPE_CONFIG_MAP`.
  - `robot_type` is specified by `DATASET_NAMED_MIXTURES` in [`mixtures.py`](./starVLA/dataloader/gr00t_lerobot/mixtures.py): the dict key corresponds to `datasets.vla_data.data_mix` in the YAML training config, and the value is a tuple of sub-datasets. Each sub-dataset tuple contains three items: subdirectory, version, and `robot_type`. The `robot_type` selects the corresponding config for state/action normalization and other field alignment.
  - Finally, update the YAML config accordingly and launch training.

- **Human Video:** You can implement your own DataLoader and update the mapping from `dataset_py` to a dataloader in `build_dataloader` within [`./starVLA/dataloader/__init__.py`](./starVLA/dataloader/__init__.py). Alternatively, use our video dataloader and configure `datasets.video_data` in the YAML file:
  - dataset_py: use our video dataloader (no change needed)
  - video_dir: directory that contains video files; each file is named by its `index`, and the suffix is controlled by `extensions`
  - text_file: a headerless CSV where the first column is `index` and the second column is the video text description
  - CoT_prompt: prompt template for latent-action training (no change needed)
  - extensions: list of video file extensions



<a id="evaluation"></a>
## 📊 Evaluation

Download the model checkpoints from Hugging Face: https://huggingface.co/ginwind/VLA-JEPA

**Environment:** Install the required Python packages into your `VLA-JEPA` environment:
```bash
pip install tyro matplotlib mediapy websockets msgpack
pip install numpy==1.24.4
```

<a id="libero"></a>
### LIBERO

- **LIBERO setup:** Prepare the LIBERO benchmark in a separate conda environment following the official LIBERO instructions: https://github.com/Lifelong-Robot-Learning/LIBERO

- **Configuration:** In the downloaded checkpoint folder, update `config.json` and `config.yaml` to point the following fields to your local checkpoints:
  - `framework.qwenvl.basevlm`: path to the Qwen3-VL-2B checkpoint
  - `framework.vj2_model.base_encoder`: path to the V-JEPA encoder checkpoint

- **Evaluation script:** Edit [`examples/LIBERO/eval_libero.sh`](./examples/LIBERO/eval_libero.sh) and set the `LIBERO_HOME` environment variable (line 4) to your local LIBERO code path, and set the `sim_python` variable (line 9) to the Python executable of the LIBERO conda environment. Finally, set the `your_ckpt` variable (line 11) to the path of the downloaded `LIBERO/checkpoints/VLA-JEPA-LIBERO.pt`.

- **Run evaluation:** Launch the evaluation (the script runs the four task suites in parallel across 4 GPUs):
```bash
bash ./examples/LIBERO/eval_libero.sh
```

<a id="libero-plus"></a>
### LIBERO-Plus


- **LIBERO-Plus setup:** Clone the LIBERO-Plus repository: https://github.com/sylvestf/LIBERO-plus. In [`./examples/LIBERO-Plus/libero_plus_init.py`](./examples/LIBERO-Plus/libero_plus_init.py), update line 121 to point to your `LIBERO-Plus/libero/libero/benchmark/task_classification.json`. Replace the original `LIBERO-Plus/libero/libero/benchmark/__init__.py` with the provided modified implementation (see [`./examples/LIBERO-Plus/libero_plus_init.py`](./examples/LIBERO-Plus/libero_plus_init.py)) to enable evaluation over perturbation dimensions. Finally, follow the official LIBERO-Plus installation instructions and build the benchmark in a separate conda environment.

- **Configuration:** In the downloaded checkpoint folder, update `config.json` and `config.yaml` to point the following fields to your local checkpoints:
  - `framework.qwenvl.basevlm`: path to the Qwen3-VL-2B checkpoint
  - `framework.vj2_model.base_encoder`: path to the V-JEPA encoder checkpoint

- **Evaluation script:** Edit [`examples/LIBERO-Plus/eval_libero_plus.sh`](./examples/LIBERO-Plus/eval_libero_plus.sh) and set the `LIBERO_HOME` environment variable (line 4) to your local LIBERO-Plus code path, and set the `sim_python` variable (line 9) to the Python executable of the LIBERO-Plus conda environment. Finally, set the `your_ckpt` variable (line 11) to the path of the downloaded `LIBERO/checkpoints/VLA-JEPA-LIBERO.pt`.

- **Run evaluation:** Launch the evaluation (the script runs the seven pertubation dimensions in parallel across 7 GPUs):
```bash
bash ./examples/LIBERO-Plus/eval_libero_plus.sh
```

<a id="simplerenv"></a>
### SimplerEnv

- **SimplerEnv setup:** Clone the SimplerEnv repository: https://github.com/simpler-env/SimplerEnv and follow the official SimplerEnv installation instructions and build the benchmark in a separate conda environment.

- **Configuration:** In the downloaded checkpoint folder, update `config.json` and `config.yaml` to point the following fields to your local checkpoints:
  - `framework.qwenvl.basevlm`: path to the Qwen3-VL-2B checkpoint
  - `framework.vj2_model.base_encoder`: path to the V-JEPA encoder checkpoint

- **Evaluation script:** Edit [`examples/SimplerEnv/eval_files/auto_eval_scripts/batch_evaluate.sh`](examples/SimplerEnv/eval_files/auto_eval_scripts/batch_evaluate.sh) and set the `SimplerEnv_PATH` environment variable to your local SimplerEnv code path, and set the `sim_python` variable to the Python executable of the SimplerEnv conda environment. Finally, set the `MODEL_PATH` variable to the path of the downloaded `SimplerEnv/checkpoints/VLA-JEPA-Simpler.pt`.

- **Run evaluation:** Launch the evaluation:
```bash
bash examples/SimplerEnv/eval_files/auto_eval_scripts/batch_evaluate.sh
```

- **Compute success rates:** After the previous step, SimplerEnv will generate evaluation rollout videos for each sub-task. You can then compute task success rates with [`examples/SimplerEnv/eval_files/auto_eval_scripts/calc_success_rate.sh`](examples/SimplerEnv/eval_files/auto_eval_scripts/calc_success_rate.sh) as follows:
```bash
# <task_suite> must be one of: pick_coke_can | move_near | drawer | long_horizon_apple_in_drawer | bridge_put_on.
# Note: bridge_put_on corresponds to the WidowX robot evaluation; the other four correspond to the Google Robot evaluation.
# <model_path> is the path to `VLA-JEPA-Simpler.pt`, and <log_dir> is the root directory that contains the generated videos
# (by default, this is saved under `./results` within the evaluation output directory).
bash ./examples/SimplerEnv/eval_files/auto_eval_scripts/calc_success_rate.sh <task_suite> <model_path> <log_dir>
```

**Notes:** Ensure each process has access to a GPU and verify that all checkpoint paths in the configuration files are correct before running the evaluation. For LIBERO, we evaluate the 4 task suites in parallel on 4 GPUs. For LIBERO-Plus and SimplerEnv, we run evaluations in parallel on 8 GPUs. If you have fewer GPUs available, modify the parallelization logic in the launch scripts accordingly.


<a id="license"></a>
## ⚖️ License

VLA-JEPA's original code and contributions are licensed under the [Apache License 2.0](./LICENSE). Portions derived from starVLA and other third-party projects remain subject to their original licenses and attribution requirements. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md) and the relevant source-file headers for details.

<a id="acknowledgement"></a>
## 🤝 Acknowledgement

We extend our sincere gratitude to the [starVLA](https://github.com/starVLA/starVLA) project and the [V-JEPA2](https://github.com/facebookresearch/vjepa2) project for their invaluable open-source contributions.

<a id="citation"></a>
## 📝 Citation

If you find our code or models useful in your work, please cite [our paper](https://arxiv.org/abs/2602.10098):
```
@misc{vlajepa2026,
          title={VLA-JEPA: Enhancing Vision-Language-Action Model with Latent World Model}, 
          author={Jingwen Sun and Wenyao Zhang and Zekun Qi and Shaojie Ren and Zezhi Liu and Hanxin Zhu and Guangzhong Sun and Xin Jin and Zhibo Chen},
          year={2026},
          eprint={2602.10098},
          archivePrefix={arXiv},
          primaryClass={cs.RO},
          url={https://arxiv.org/abs/2602.10098}, 
    }
```
