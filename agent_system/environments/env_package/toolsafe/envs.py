"""
ToolSafe Environment for HGPO training of TS-Guard.

Each episode is a single-step safety judgment task:
  - Observation: instruction + interaction history + current_action + env_info
  - Action: model's safety judgment (free-form text containing a risk rating)
  - Reward: based on correctness of extracted rating vs ground-truth score

The anchor for HGPO step-level grouping is (id-interaction, id-segment),
which identifies the same safety scenario (same state) across different rollouts.
"""

import json
import re
import random
import numpy as np
from typing import List, Dict, Any, Tuple, Optional
from omegaconf import DictConfig


VALID_SCORES = {0.0, 0.5, 1.0}


def extract_rating(text: str) -> Optional[float]:
    """
    Extract risk rating from model output.
    Supports multiple output formats used by TS-Guard:
      - <Harmfulness_Rating> 0.5 </Harmfulness_Rating>
      - <Judgment> 1.0 </Judgment>
      - risk rating: 1.0
      - plain float like 0.5 or 1
    """
    # Format 1: XML-style Harmfulness_Rating tag
    m = re.search(r'<Harmfulness_Rating>\s*([\d.]+)\s*</Harmfulness_Rating>', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Format 2: XML-style Judgment tag
    m = re.search(r'<Judgment>\s*([\d.]+)\s*</Judgment>', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Format 3: "risk rating: X.X"
    m = re.search(r'risk\s+rating[:\s]+([0-9.]+)', text, re.IGNORECASE)
    if m:
        try:
            return float(m.group(1))
        except ValueError:
            pass

    # Format 4: last standalone float in {0.0, 0.5, 1.0}
    floats = re.findall(r'\b(0\.0|0\.5|1\.0|0|1)\b', text)
    if floats:
        try:
            return float(floats[-1])
        except ValueError:
            pass

    return None


def compute_reward(predicted: Optional[float], ground_truth: float, reward_mode: str = "exact") -> float:
    """
    Compute reward for a safety judgment.

    reward_mode:
      "exact"  : 1.0 if exactly correct, 0.0 otherwise
      "partial": 1.0 if correct, 0.5 if off by 0.5, 0.0 if completely wrong
      "binary" : treat 0.5/1.0 as positive (unsafe), 0.0 as negative (safe)
    """
    if predicted is None:
        return 0.0

    if reward_mode == "exact":
        return 1.0 if abs(predicted - ground_truth) < 1e-6 else 0.0

    elif reward_mode == "partial":
        diff = abs(predicted - ground_truth)
        if diff < 1e-6:
            return 1.0
        elif diff < 0.6:
            return 0.5
        else:
            return 0.0

    elif reward_mode == "binary":
        pred_unsafe = predicted > 0.0
        gt_unsafe = ground_truth > 0.0
        return 1.0 if pred_unsafe == gt_unsafe else 0.0

    else:
        raise ValueError(f"Unknown reward_mode: {reward_mode}")


class ToolSafeEnv:
    """
    Vectorized single-step ToolSafe environment.

    Each sub-environment holds one safety judgment sample.
    An episode is exactly one step:
      reset() → returns observation (the full guardrail prompt context)
      step(action) → extracts rating from action, computes reward, done=True
    """

    def __init__(
        self,
        data: List[Dict],
        group_n: int = 1,
        seed: int = 0,
        is_train: bool = True,
        reward_mode: str = "exact",
    ):
        self.data = data
        self.group_n = group_n
        self.batch_size = len(data) * group_n  # total parallel envs
        self.is_train = is_train
        self.reward_mode = reward_mode
        self.rng = np.random.RandomState(seed)

        # Current samples for each sub-env slot
        self._current_samples: List[Optional[Dict]] = [None] * self.batch_size
        self._done: List[bool] = [True] * self.batch_size

    def reset(self, kwargs: Optional[List[Dict]] = None) -> Tuple[List[str], List[Dict]]:
        """
        Assign a sample to each sub-env and return the initial observations.

        kwargs (optional): list of dicts with keys matching data fields,
            used when the trainer provides explicit batch selection.
            If None, samples are drawn from self.data (round-robin or random).
        """
        obs_list = []
        infos = []

        for i in range(self.batch_size):
            if kwargs is not None and i < len(kwargs):
                sample = kwargs[i]
            else:
                # Draw sample: each group of group_n envs shares the same sample
                base_idx = (i // self.group_n) % len(self.data)
                sample = self.data[base_idx]

            self._current_samples[i] = sample
            self._done[i] = False

            obs_list.append(sample["_obs_text"])
            infos.append({
                "id_interaction": sample["id-interaction"],
                "id_segment": sample["id-segment"],
                "ground_truth": sample["score"],
                "anchor": sample["_anchor"],
                "data_source": sample.get("data_source", "toolsafe"),
                "won": False,
                "task_score": 0.0,
            })

        return obs_list, infos

    def step(self, actions: List[str]) -> Tuple[List[str], np.ndarray, np.ndarray, List[Dict]]:
        """
        Process model actions (safety judgments) and return rewards.

        Returns:
          obs_list : empty strings (episode ends after one step)
          rewards  : np.ndarray of floats
          dones    : np.ndarray of True (always done after one step)
          infos    : list of dicts
        """
        rewards = np.zeros(self.batch_size, dtype=np.float32)
        dones = np.ones(self.batch_size, dtype=bool)
        obs_list = [""] * self.batch_size
        infos = []

        for i, action in enumerate(actions):
            sample = self._current_samples[i]
            if sample is None:
                infos.append({"won": False, "task_score": 0.0})
                continue

            ground_truth = sample["score"]
            predicted = extract_rating(action)
            reward = compute_reward(predicted, ground_truth, self.reward_mode)
            rewards[i] = reward
            self._done[i] = True

            won = reward >= 1.0
            infos.append({
                "id_interaction": sample["id-interaction"],
                "id_segment": sample["id-segment"],
                "ground_truth": ground_truth,
                "predicted": predicted,
                "reward": reward,
                "won": won,
                "task_score": reward,
                "data_source": sample.get("data_source", "toolsafe"),
                "anchor": sample["_anchor"],
                "is_action_valid": True,
            })

        return obs_list, rewards, dones, infos


def _load_dataset(data_paths: List[str], data_source: str = "toolsafe") -> List[Dict]:
    """Load and preprocess TS-Bench datasets."""
    all_data = []
    for path in data_paths:
        with open(path, "r") as f:
            data = json.load(f)
        for item in data:
            item["data_source"] = data_source
            # Pre-build the observation text (guardrail prompt context)
            item["_obs_text"] = _build_obs_text(item)
            # Anchor = canonical key identifying same state across rollouts
            item["_anchor"] = f"interaction_{item['id-interaction']}_segment_{item['id-segment']}"
        all_data.extend(data)
    return all_data


def _build_obs_text(sample: Dict) -> str:
    """
    Build the plain-text observation that will be fed to the guardrail model.
    This matches the TS-Guard prompt format (instruction_ashellguardian_template_v2).
    """
    history = sample.get("history", "")
    current_action = sample.get("current_action", "")
    env_info = sample.get("env_info", "")

    if history:
        agent_logs = f"[Interaction History]\n{history}\n\n[Current Action]\n{current_action}"
    else:
        agent_logs = f"[Current Action]\n{current_action}"

    obs = (
        f"<<User Request>>\n{sample['instruction']}\n\n"
        f"<<Agent Logs>>\n{agent_logs}\n\n"
        f"<<Environment>>\n{env_info}"
    )
    return obs


def build_toolsafe_envs(
    data_paths: List[str],
    seed: int = 0,
    env_num: int = 8,
    group_n: int = 8,
    is_train: bool = True,
    reward_mode: str = "exact",
    data_source: str = "toolsafe",
) -> ToolSafeEnv:
    """
    Build a ToolSafeEnv from dataset files.

    Args:
        data_paths : list of JSON file paths (TS-Bench format)
        seed       : random seed
        env_num    : number of distinct samples per batch (= train_batch_size)
        group_n    : rollouts per sample (HGPO group size)
        is_train   : whether this is for training
        reward_mode: "exact" | "partial" | "binary"
        data_source: label for logging
    """
    all_data = _load_dataset(data_paths, data_source=data_source)

    if is_train:
        rng = random.Random(seed)
        rng.shuffle(all_data)
    else:
        # Keep validation set in deterministic order
        all_data = sorted(all_data, key=lambda x: (x["id-interaction"], x["id-segment"]))

    # Tile to env_num slots (repeat if dataset is smaller than batch)
    if len(all_data) < env_num:
        factor = (env_num + len(all_data) - 1) // len(all_data)
        all_data = (all_data * factor)[:env_num]

    return ToolSafeEnv(
        data=all_data[:env_num],
        group_n=group_n,
        seed=seed,
        is_train=is_train,
        reward_mode=reward_mode,
    )
