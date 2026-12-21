#!/bin/bash

export PYTHONDONTWRITEBYTECODE=1
export LIBERO_HOME=/workspace/VLA-JEPA/LIBERO-plus
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero

export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME} # let eval_libero find the LIBERO tools
export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo
export sim_python=/root/miniconda/envs/libero_plus/bin/python
export vla_python=/root/miniconda/envs/VLA_JEPA/bin/python # policy server conda path
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLA_ATTN_IMPLEMENTATION=${VLA_ATTN_IMPLEMENTATION:-sdpa} # T4: flash_attn ABI mismatch

# This script runs our J-GATC method by default.
# Use VLA_J_GATC=0 to evaluate the original VLA-JEPA baseline.
export VLA_J_GATC=${VLA_J_GATC:-1}
server_gatc_args=()
eval_gatc_args=()
if [ "${VLA_J_GATC}" = "1" ]; then
    server_gatc_args+=(--use_j_gatc)
    eval_gatc_args+=(--args.use-j-gatc)
fi

result_root=${RESULT_ROOT:-result_liberoplus_ours}
your_ckpt=/workspace/checkpoints/VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt

folder_name=$(echo "$your_ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')

items=("Background Textures" "Camera Viewpoints" "Language Instructions" "Light Conditions" "Objects Layout" "Robot Initial States" "Sensor Noise")

# Optional: run only a subset, separated by "|".
# Example: PERTURBATIONS="Light Conditions|Objects Layout" bash ...
if [ -n "${PERTURBATIONS:-}" ]; then
    IFS='|' read -r -a items <<< "${PERTURBATIONS}"
fi

task_suite_name=libero_mix

host="127.0.0.1"
base_port=14082
unnorm_key="franka"
index=0
with_state="true"
num_trials_per_task=1 # must be 1 for perturbation evaluation

# 单卡 T4：一次只起一个 server，7 个扰动维度串行执行，避免显存溢出
for perturbation_name in "${items[@]}"
do
perturbation_file_name=${perturbation_name// /_}
index=$((index+1))
port=$((base_port+index))

video_out_path="${result_root}/plus_${task_suite_name}/${perturbation_file_name}/${folder_name}"

# Resume support: skip perturbations that already finished.
# Set FORCE_RERUN=1 to ignore existing results.
if [ "${FORCE_RERUN:-0}" != "1" ] && [ -f "${video_out_path}/eval.log" ] \
    && grep -a -q "episodes:" "${video_out_path}/eval.log" 2>/dev/null; then
    echo "[$(date)] skip ${perturbation_name}: already finished"
    continue
fi

LOG_DIR="logs/$(date +"%Y%m%d_%H%M%S")"
mkdir -p ${LOG_DIR}
mkdir -p ${video_out_path}

# export DEBUG=true

${vla_python} ./deployment/model_server/server_policy.py \
    --ckpt_path ${your_ckpt} \
    --port ${port} \
    --use_bf16 \
    --cuda 0 \
    "${server_gatc_args[@]}" > "${video_out_path}/server.log" 2>&1 &
server_pid=$!

echo "[$(date)] server for ${perturbation_name}: port=${port} pid=${server_pid}"
ready=0
for i in $(seq 1 180); do
    if grep -q "server running" "${video_out_path}/server.log" 2>/dev/null; then ready=1; break; fi
    if ! kill -0 ${server_pid} 2>/dev/null; then break; fi
    sleep 2
done
if [ ${ready} -eq 0 ]; then
    echo "[$(date)] server failed, see ${video_out_path}/server.log"
    kill ${server_pid} 2>/dev/null
    wait ${server_pid} 2>/dev/null
    continue
fi
sleep 2

${sim_python} ./examples/LIBERO/eval_libero.py \
    --args.pretrained-path ${your_ckpt} \
    --args.host "$host" \
    --args.port ${port} \
    --args.task-suite-name "$task_suite_name" \
    --args.num-trials-per-task "$num_trials_per_task" \
    --args.video-out-path "$video_out_path" \
    --args.category_value "$perturbation_name" \
    --args.with_state "$with_state" \
    "${eval_gatc_args[@]}" > "${video_out_path}/eval.log" 2>&1

kill ${server_pid} 2>/dev/null
wait ${server_pid} 2>/dev/null
echo "[$(date)] finished ${perturbation_name}"
done
    