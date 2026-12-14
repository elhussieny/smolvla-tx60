"""`lerobot-train` with the same CLI, but SmolVLA is cast to float32 where bfloat16 is a bad idea.

LeRobot 0.7.0 loads the SmolVLM2 backbone with a hard-coded torch_dtype="bfloat16" (and ignores
--policy.dtype). That is fine on Ampere/Ada/Hopper/Blackwell GPUs, but:
  * on CPU, bf16 matmuls are ~25x slower than fp32 (measured here: 81 s vs 3 s per batch-4 step);
  * on pre-Ampere GPUs (compute capability < 8.0, e.g. Quadro RTX 5000 / T4 / V100) bf16 has no
    tensor-core support and is emulated or unsupported.
In those cases the policy is cast to float32 right after it is built (before the optimizer is
created). On bf16-capable GPUs nothing changes, so this is a drop-in for `lerobot-train`.

    python train/lerobot_train_fp32.py <same flags as lerobot-train>
"""
import logging
import sys

import torch

import lerobot.scripts.lerobot_train as lt

_make_policy = lt.make_policy


def needs_fp32(device: str) -> bool:
    device = str(device)
    if device.startswith("cpu") or device.startswith("mps"):
        return True
    if device.startswith("cuda") and torch.cuda.is_available():
        idx = torch.device(device).index or 0
        return torch.cuda.get_device_capability(idx)[0] < 8
    return False


def _make_policy_fp32(*args, **kwargs):
    policy = _make_policy(*args, **kwargs)
    if needs_fp32(policy.config.device):
        policy = policy.float()
        logging.info("lerobot_train_fp32: policy cast to float32 (device %s has no fast bf16)",
                     policy.config.device)
    return policy


lt.make_policy = _make_policy_fp32

if __name__ == "__main__":
    sys.exit(lt.main())
