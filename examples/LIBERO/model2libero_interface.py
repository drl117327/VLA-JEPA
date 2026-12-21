from __future__ import annotations

from collections import deque
from typing import Optional, Sequence
import logging
import os
import cv2 as cv
import matplotlib.pyplot as plt
import numpy as np

from deployment.model_server.tools.websocket_policy_client import WebsocketClientPolicy

from examples.SimplerEnv.eval_files.adaptive_ensemble import AdaptiveEnsembler
from typing import Dict
import numpy as np
from pathlib import Path

from starVLA.model.tools import read_mode_config


class M1Inference:
    def __init__(
        self,
        policy_ckpt_path,
        unnorm_key: Optional[str] = None,
        policy_setup: str = "franka",
        horizon: int = 0,
        action_ensemble = True,
        action_ensemble_horizon: Optional[int] = 3, # different cross sim
        image_size: list[int] = [224, 224],
        use_ddim: bool = True,
        num_ddim_steps: int = 10,
        adaptive_ensemble_alpha = 0.1,
        host="0.0.0.0",
        port=10095,
        use_j_gatc: bool = False,
        wm_history_frames: int = 8,
        wm_low_quantile: float = 0.3,
        wm_high_quantile: float = 0.7,
        wm_fast_steps: int = 2,
        wm_mid_steps: int = 3,
        wm_slow_steps: int = 4,
    ) -> None:
        
        # build client to connect server policy
        self.client = WebsocketClientPolicy(host, port)
        self.policy_setup = policy_setup
        self.unnorm_key = unnorm_key

        print(f"*** policy_setup: {policy_setup}, unnorm_key: {unnorm_key} ***")
        self.use_ddim = use_ddim
        self.num_ddim_steps = num_ddim_steps
        self.image_size = image_size
        self.use_j_gatc = bool(use_j_gatc) or os.getenv("VLA_J_GATC", "0") == "1"
        self.wm_history_frames = int(wm_history_frames)
        self.wm_low_quantile = float(wm_low_quantile)
        self.wm_high_quantile = float(wm_high_quantile)
        self.wm_fast_steps = int(wm_fast_steps)
        self.wm_mid_steps = int(wm_mid_steps)
        self.wm_slow_steps = int(wm_slow_steps)
        env_flow_steps = os.getenv("VLA_FLOW_STEPS", "")
        self.fixed_flow_steps = int(env_flow_steps) if env_flow_steps else None
        if self.fixed_flow_steps is not None and not self.use_j_gatc:
            print(f"[fixed flow steps] {self.fixed_flow_steps}")
        self.gate_mode = (os.getenv("VLA_GATE_MODE", "jepa") or "jepa").strip().lower()
        self.no_warmstart = os.getenv("VLA_NO_WARMSTART", "0") == "1"
        self.fixed_stride = os.getenv("VLA_FIXED_STRIDE", "0") == "1"
        if self.use_j_gatc:
            print(
                f"[J-GATC] gate_mode={self.gate_mode} no_warmstart={self.no_warmstart} "
                f"fixed_stride={self.fixed_stride}"
            )
        self.horizon = max(int(horizon), self.wm_history_frames) if self.use_j_gatc else horizon #0
        self.action_ensemble = action_ensemble
        self.adaptive_ensemble_alpha = adaptive_ensemble_alpha
        self.action_ensemble_horizon = action_ensemble_horizon
        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.task_description = None
        self.image_history = deque(maxlen=self.horizon)
        if self.action_ensemble:
            self.action_ensembler = AdaptiveEnsembler(self.action_ensemble_horizon, self.adaptive_ensemble_alpha)
        else:
            self.action_ensembler = None
        self.num_image_history = 0

        # J-GATC state. Default policy is identical to the original fixed schedule.
        self.wm_errors = deque(maxlen=100)
        self.current_stride = None
        self.current_num_steps = None
        self.current_t0 = 0.0
        self._last_norm_chunk = None
        self._active_chunk_size = None
        self._chunk_start_step = None

        self.action_norm_stats = self.get_action_stats(self.unnorm_key, policy_ckpt_path=policy_ckpt_path)
        self.action_chunk_size = self.get_action_chunk_size(policy_ckpt_path=policy_ckpt_path)
        

    def _add_image_to_history(self, images) -> None:
        self.image_history.append(list(images) if isinstance(images, (list, tuple)) else [images])
        self.num_image_history = min(self.num_image_history + 1, self.horizon)

    def _wm_payload(self) -> Dict:
        """Build the extra J-GATC fields sent to the policy server."""
        if not self.use_j_gatc or len(self.image_history) == 0:
            return {}
        history = list(self.image_history)
        if len(history) < self.wm_history_frames:
            history = [history[0]] * (self.wm_history_frames - len(history)) + history
        else:
            history = history[-self.wm_history_frames:]
        num_views = len(history[0]) if isinstance(history[0], (list, tuple)) else 1
        views = []
        for view_idx in range(num_views):
            frames = [
                entry[view_idx] if isinstance(entry, (list, tuple)) else entry
                for entry in history
            ]
            views.append([cv.resize(frame, (256, 256), interpolation=cv.INTER_AREA) for frame in frames])
        return {
            "history_images": [views],
            "use_j_gatc": True,
            "num_flow_steps": self.current_num_steps,
            "flow_t0": self.current_t0,
            "prev_chunk": None if self.no_warmstart else self._last_norm_chunk,
        }

    def _update_gatc_policy(self, wm_error) -> None:
        """Map the JEPA latent error to stride / flow steps without any training."""
        if wm_error is None:
            return
        errors = np.asarray(wm_error, dtype=np.float32).reshape(-1)
        if errors.size == 0 or not np.isfinite(errors[0]):
            return
        self.wm_errors.append(float(errors[0]))

        if self.gate_mode in ("fixed_fast", "fixed_mid", "fixed_slow"):
            # Fixed-schedule ablation gates: ignore wm_error when picking the tier.
            mode = {"fixed_fast": "low", "fixed_mid": "mid", "fixed_slow": "high"}[self.gate_mode]
        elif self.gate_mode == "random":
            # Random gate with the same 30/40/30 tier budget as the quantile split.
            r = float(np.random.rand())
            if r < self.wm_low_quantile:
                mode = "low"
            elif r < self.wm_high_quantile:
                mode = "mid"
            else:
                mode = "high"
        elif len(self.wm_errors) >= 10:
            low = float(np.quantile(self.wm_errors, self.wm_low_quantile))
            high = float(np.quantile(self.wm_errors, self.wm_high_quantile))
            current = float(errors[0])
            if current <= low:
                mode = "low"
            elif current >= high:
                mode = "high"
            else:
                mode = "mid"
        else:
            mode = "mid"

        if mode == "low":
            self.current_stride = self.action_chunk_size
            self.current_num_steps = self.wm_fast_steps
            self.current_t0 = 0.15 if self._last_norm_chunk is not None else 0.0
        elif mode == "high":
            self.current_stride = max(2, self.action_chunk_size // 3)
            self.current_num_steps = self.wm_slow_steps
            self.current_t0 = 0.0
            self._last_norm_chunk = None
        else:
            self.current_stride = max(2, int(self.action_chunk_size * 0.6))
            self.current_num_steps = self.wm_mid_steps
            self.current_t0 = 0.08 if self._last_norm_chunk is not None else 0.0

        if self.fixed_stride:
            self.current_stride = self.action_chunk_size
        if self.no_warmstart:
            self.current_t0 = 0.0

        logging.info(
            "J-GATC wm_error=%.4f mode=%s num_flow_steps=%d stride=%d gate=%s t0=%.2f",
            float(errors[0]), mode, self.current_num_steps, self.current_stride,
            self.gate_mode, self.current_t0,
        )

    def reset(self, task_description: str) -> None:
        self.task_description = task_description
        self.image_history.clear()
        if self.action_ensemble:
            self.action_ensembler.reset()
        self.num_image_history = 0

        self.sticky_action_is_on = False
        self.gripper_action_repeat = 0
        self.sticky_gripper_action = 0.0
        self.previous_gripper_action = None

        self.wm_errors.clear()
        self.current_stride = None
        self.current_num_steps = None
        self.current_t0 = 0.0
        self._last_norm_chunk = None
        self._active_chunk_size = None
        self._chunk_start_step = None
        if self.use_j_gatc:
            try:
                self.client.reset(task_description)
            except Exception:
                pass


    def step(
        self, 
        images, 
        task_description: Optional[str] = None,
        state: Optional[np.ndarray] = None,
        step: int = 0,
        **kwargs
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
        """
        Perform one step of inference
        :param image: Input image in the format (H, W, 3), type uint8
        :param task_description: Task description text
        :return: (raw action, processed action)
        """

        if task_description is not None:
            if task_description != self.task_description:
                self.reset(task_description)

        # image: Image.Image = Image.fromarray(image)

        images = [self._resize_image(image) for image in images]
        if self.use_j_gatc:
            self._add_image_to_history(images)

        vla_input = {
            "batch_images": [images],
            "instructions": [self.task_description],
            "unnorm_key": self.unnorm_key,
            "do_sample": False,
            "use_ddim": self.use_ddim,
            "num_ddim_steps": self.num_ddim_steps,
        }

        if state is not None:
            vla_input["state"] = [state]  # add batch dim

        if self.fixed_flow_steps is not None and not self.use_j_gatc:
            vla_input["num_flow_steps"] = self.fixed_flow_steps

        if self.use_j_gatc:
            stride = self.current_stride or self.action_chunk_size
            need_infer = self._chunk_start_step is None or (step - self._chunk_start_step) >= stride
        else:
            need_infer = step % self.action_chunk_size == 0

        if need_infer:
            vla_input.update(self._wm_payload())
            response = self.client.infer(vla_input)
            # unnormalize the action
            normalized_actions = response["data"]["normalized_actions"][0]
            self.raw_actions = self.unnormalize_actions(normalized_actions=normalized_actions, action_norm_stats=self.action_norm_stats)
            self._last_norm_chunk = np.array(normalized_actions, copy=True)
            self._active_chunk_size = self._last_norm_chunk.shape[0]
            self._chunk_start_step = step
            if self.use_j_gatc:
                self._update_gatc_policy(response["data"].get("j_gatc", {}).get("wm_error"))

        if self._chunk_start_step is None:
            self._chunk_start_step = step
        chunk_idx = min(max(step - self._chunk_start_step, 0), self._active_chunk_size - 1)
        raw_actions = self.raw_actions[chunk_idx][None]

        raw_action = {
            "world_vector": np.array(raw_actions[0, :3]),
            "rotation_delta": np.array(raw_actions[0, 3:6]),
            "open_gripper": np.array(raw_actions[0, 6:7]),  # range [0, 1]; 1 = open; 0 = close
        }

        return {"raw_action": raw_action, "raw_actions": raw_actions[:7]}

    @staticmethod
    def unnormalize_actions(normalized_actions: np.ndarray, action_norm_stats: Dict[str, np.ndarray]) -> np.ndarray:
        mask = action_norm_stats.get("mask", np.ones_like(action_norm_stats["min"], dtype=bool))
        action_high, action_low = np.array(action_norm_stats["max"]), np.array(action_norm_stats["min"])
        normalized_actions = np.clip(normalized_actions, -1, 1)
        normalized_actions[:, 6] = np.where(normalized_actions[:, 6] < 0.5, 0, 1) 
        actions = np.where(
            mask,
            0.5 * (normalized_actions + 1) * (action_high - action_low) + action_low,
            normalized_actions,
        )
        
        return actions

    @staticmethod
    def get_action_stats(unnorm_key: str, policy_ckpt_path) -> dict:
        """
        Duplicate stats accessor (retained for backward compatibility).
        """
        policy_ckpt_path = Path(policy_ckpt_path)
        model_config, norm_stats = read_mode_config(policy_ckpt_path)  # read config and norm_stats

        unnorm_key = M1Inference._check_unnorm_key(norm_stats, unnorm_key)
        return norm_stats[unnorm_key]["action"]

    @staticmethod
    def get_action_chunk_size(policy_ckpt_path):
        model_config, _ = read_mode_config(policy_ckpt_path)  # read config and norm_stats
        # import ipdb; ipdb.set_trace()
        return model_config['framework']['action_model']['future_action_window_size'] + 1


    def _resize_image(self, image: np.ndarray) -> np.ndarray:
        image = cv.resize(image, tuple(self.image_size), interpolation=cv.INTER_AREA)
        return image

    def visualize_epoch(
        self, predicted_raw_actions: Sequence[np.ndarray], images: Sequence[np.ndarray], save_path: str
    ) -> None:
        images = [self._resize_image(image) for image in images]
        ACTION_DIM_LABELS = ["x", "y", "z", "roll", "pitch", "yaw", "grasp"]

        img_strip = np.concatenate(np.array(images[::3]), axis=1)

        # set up plt figure
        figure_layout = [["image"] * len(ACTION_DIM_LABELS), ACTION_DIM_LABELS]
        plt.rcParams.update({"font.size": 12})
        fig, axs = plt.subplot_mosaic(figure_layout)
        fig.set_size_inches([45, 10])

        # plot actions
        pred_actions = np.array(
            [
                np.concatenate([a["world_vector"], a["rotation_delta"], a["open_gripper"]], axis=-1)
                for a in predicted_raw_actions
            ]
        )
        for action_dim, action_label in enumerate(ACTION_DIM_LABELS):
            # actions have batch, horizon, dim, in this example we just take the first action for simplicity
            axs[action_label].plot(pred_actions[:, action_dim], label="predicted action")
            axs[action_label].set_title(action_label)
            axs[action_label].set_xlabel("Time in one episode")

        axs["image"].imshow(img_strip)
        axs["image"].set_xlabel("Time in one episode (subsampled)")
        plt.legend()
        plt.savefig(save_path)
    
    @staticmethod
    def _check_unnorm_key(norm_stats, unnorm_key):
        """
        Duplicate helper (retained for backward compatibility).
        See primary _check_unnorm_key above.
        """
        if unnorm_key is None:
            assert len(norm_stats) == 1, (
                f"Your model was trained on more than one dataset, "
                f"please pass a `unnorm_key` from the following options to choose the statistics "
                f"used for un-normalizing actions: {norm_stats.keys()}"
            )
            unnorm_key = next(iter(norm_stats.keys()))

        assert unnorm_key in norm_stats, (
            f"The `unnorm_key` you chose is not in the set of available dataset statistics, "
            f"please choose from: {norm_stats.keys()}"
        )
        return unnorm_key