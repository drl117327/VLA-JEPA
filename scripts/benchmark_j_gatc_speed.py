import argparse
import os
import time

os.environ.setdefault("VLA_ATTN_IMPLEMENTATION", "sdpa")

import numpy as np
import torch
from PIL import Image

from starVLA.model.framework.base_framework import baseframework


def make_inputs(image_size=224, history_size=256, history_frames=8):
    batch_images = [[
        Image.new("RGB", (image_size, image_size), (120, 140, 160)),
        Image.new("RGB", (image_size, image_size), (90, 110, 130)),
    ]]
    instructions = ["open the middle drawer of the cabinet"]
    state = np.random.randn(1, 1, 8).astype(np.float32)
    prev_chunk = np.random.randn(7, 7).astype(np.float32)

    view0 = [Image.new("RGB", (history_size, history_size), (120, 140, 160))] * history_frames
    view1 = [Image.new("RGB", (history_size, history_size), (90, 110, 130))] * history_frames
    history_images = [[view0, view1]]
    return batch_images, instructions, state, prev_chunk, history_images


def measure(fn, warmup, repeat):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(repeat):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - start) / repeat


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", default="/workspace/checkpoints/VLA-JEPA/LIBERO/checkpoints/VLA-JEPA-LIBERO.pt")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--cuda", type=int, default=0)
    args = parser.parse_args()

    torch.cuda.set_device(args.cuda)
    model = baseframework.from_pretrained(args.ckpt)
    model = model.to(f"cuda:{args.cuda}").eval()
    if not hasattr(model, "predict_action"):
        raise RuntimeError("Checkpoint is not a VLA-JEPA framework.")

    batch_images, instructions, state, prev_chunk, history_images = make_inputs()

    cases = {
        "baseline_original": dict(
            use_j_gatc=False,
            num_flow_steps=None,
            flow_t0=0.0,
            prev_chunk=None,
            history_images=None,
        ),
        "flow2_no_jepa": dict(
            use_j_gatc=False,
            num_flow_steps=2,
            flow_t0=0.15,
            prev_chunk=prev_chunk,
            history_images=None,
        ),
        "ours_low_error": dict(
            use_j_gatc=True,
            num_flow_steps=2,
            flow_t0=0.15,
            prev_chunk=prev_chunk,
            history_images=history_images,
        ),
        "ours_mid_error": dict(
            use_j_gatc=True,
            num_flow_steps=3,
            flow_t0=0.08,
            prev_chunk=prev_chunk,
            history_images=history_images,
        ),
        "ours_high_error": dict(
            use_j_gatc=True,
            num_flow_steps=4,
            flow_t0=0.0,
            prev_chunk=None,
            history_images=history_images,
        ),
    }

    results = {}
    for name, kwargs in cases.items():
        def call():
            return model.predict_action(
                batch_images=batch_images,
                instructions=instructions,
                state=state,
                **kwargs,
            )
        results[name] = measure(call, args.warmup, args.repeat)

    base_ms = results["baseline_original"] * 1000.0
    print(f"checkpoint: {args.ckpt}")
    print(f"device: {torch.cuda.get_device_name(args.cuda)}")
    print(f"warmup={args.warmup}, repeat={args.repeat}")
    print(f"{'case':<20} {'ms/call':>10} {'Hz':>10} {'speedup_vs_base':>18}")
    for name, sec in results.items():
        ms = sec * 1000.0
        hz = 1.0 / sec
        speedup = base_ms / ms
        print(f"{name:<20} {ms:>10.2f} {hz:>10.2f} {speedup:>17.2f}x")


if __name__ == "__main__":
    main()
