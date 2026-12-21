#!/bin/bash

export PYTHONDONTWRITEBYTECODE=1
export LIBERO_HOME=/workspace/VLA-JEPA/LIBERO # your LIBERO code path
export LIBERO_CONFIG_PATH=${LIBERO_HOME}/libero

export PYTHONPATH=$PYTHONPATH:${LIBERO_HOME} # let eval_libero find the LIBERO tools
export PYTHONPATH=$(pwd):${PYTHONPATH} # let LIBERO find the websocket tools from main repo
export sim_python=/root/miniconda/envs/libero/bin/python # your LIBERO conda path
export vla_python=/root/miniconda/envs/VLA_JEPA/bin/python # policy server conda path (pyenv shim may shadow `python`)
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export VLA_ATTN_IMPLEMENTATION=${VLA_ATTN_IMPLEMENTATION:-sdpa} # 本机 flash_attn 与 torch ABI 不兼容

# Set VLA_J_GATC=1 to run all four suites with our method.
# Default is 0, i.e. original VLA-JEPA.
export VLA_J_GATC=${VLA_J_GATC:-0}
server_gatc_args=()
eval_gatc_args=()
if [ "${VLA_J_GATC}" = "1" ]; then
    server_gatc_args+=(--use_j_gatc)
    eval_gatc_args+=(--args.use-j-gatc)
fi

result_root=${RESULT_ROOT:-results_drl}
your_ckpt=/workspace/checkpoints/VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt
folder_name=$(echo "$your_ckpt" | awk -F'/' '{print $(NF-2)"_"$(NF-1)"_"$NF}')

items=("libero_spatial" "libero_10")
if [ -n "${LIBERO_TASKS:-}" ]; then
    IFS='|' read -r -a items <<< "${LIBERO_TASKS}"
fi
host="127.0.0.1"
base_port=${BASE_PORT:-15082}
unnorm_key="franka"
index=0
num_trials_per_task=${NUM_TRIALS_PER_TASK:-50}
with_state="true"

# 单卡 T4：一次只起一个 server，四个 task suite 串行执行，避免多份模型同时占显存
for task_suite_name in "${items[@]}"
do
    index=$((index+1))
    port=$((base_port+index))

    video_out_path="${result_root}/${task_suite_name}/${folder_name}"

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

    echo "[$(date)] server for ${task_suite_name}: port=${port} pid=${server_pid}"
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
        --args.with_state "$with_state" \
        "${eval_gatc_args[@]}" > "${video_out_path}/eval.log" 2>&1

    kill ${server_pid} 2>/dev/null
    wait ${server_pid} 2>/dev/null
    echo "[$(date)] finished ${task_suite_name}"
done