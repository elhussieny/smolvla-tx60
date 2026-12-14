"""Held-out evaluation of a SmolVLA checkpoint on a LeRobot dataset (no environment rollouts).

Two quantities, both on every frame of the given episodes:
  * flow-matching loss, the training objective, with the noise and the flow time fixed per frame (seeded
    by the frame index), so that all checkpoints are scored on identical noise and are comparable;
  * open-loop action error: the chunk sampled from the policy (noise fixed per frame) against the
    recorded expert chunk, over the first 25 actions (the executed part): mean absolute joint error
    [deg] and gripper error [mm].

    python heldout_loss.py --checkpoint CKPT --root data/tx60_multi_heldout
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import torch


def evaluate(ckpt: str, root: str, repo_id: str, max_frames: int = 0, n_episodes: int = 60,
             batch_size: int = 32, he: int = 25, act_every: int = 1) -> dict:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    policy = SmolVLAPolicy.from_pretrained(ckpt)
    policy.config.device = dev
    policy.to(dev).float().eval()
    pre, post = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=ckpt,
        preprocessor_overrides={"device_processor": {"device": dev}},
        postprocessor_overrides={"device_processor": {"device": dev}})

    meta = LeRobotDataset(repo_id, root=root).meta
    eps = list(range(min(n_episodes, meta.total_episodes)))
    fps = meta.fps
    delta = {"action": [i / fps for i in policy.config.action_delta_indices]}
    ds = LeRobotDataset(repo_id, root=root, episodes=eps, delta_timestamps=delta)
    idx = np.arange(len(ds))
    if max_frames and len(idx) > max_frames:
        idx = idx[np.linspace(0, len(idx) - 1, max_frames).astype(int)]
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=batch_size,
                                         shuffle=False, num_workers=6)
    model = policy.model
    losses, jerr, gerr = [], [], []
    start = 0
    for batch in loader:
        bsz = batch["action"].shape[0]
        gt = batch["action"][:, :he].clone()                      # (B, he, 7), unnormalised
        pad = batch["action_is_pad"][:, :he].clone()
        b = pre(batch)
        shape = (bsz, policy.config.chunk_size, policy.config.max_action_dim)
        noise, tm = [], []
        for j in range(bsz):                                      # noise/time fixed per frame
            g = torch.Generator().manual_seed(int(idx[start + j]))
            noise.append(torch.randn(shape[1:], generator=g))
            u = torch.rand(1, generator=g)
            # Beta(1.5, 1) inverse CDF: F(t) = t^1.5  ->  t = u^(1/1.5); scaled as in sample_time_beta
            tm.append(u.pow(1 / 1.5) * 0.999 + 0.001)
        noise = torch.stack(noise).to(dev)
        tm = torch.cat(tm).to(dev)
        with torch.no_grad():
            loss, _ = policy.forward(b, noise=noise, time=tm, reduction="none")
            losses += loss.float().cpu().tolist()
            do_act = (start // batch_size) % act_every == 0
            if do_act:
                act = post(policy.predict_action_chunk(b, noise=noise))[:, :he].float().cpu()
        if not do_act:
            start += bsz
            continue
        valid = ~pad
        dj = (act[..., :6] - gt[..., :6]).abs().mean(-1)          # rad, (B, he)
        dg = (act[..., 6] - gt[..., 6]).abs()                     # m
        for j in range(bsz):
            v = valid[j]
            jerr.append(float(np.degrees(dj[j][v].mean())))
            gerr.append(float(1e3 * dg[j][v].mean()))
        start += bsz
    return dict(n_frames=len(losses), loss=float(np.mean(losses)), loss_sem=float(np.std(losses) / np.sqrt(len(losses))),
                joint_err_deg=float(np.mean(jerr)), gripper_err_mm=float(np.mean(gerr)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--repo_id", default=None)
    ap.add_argument("--max_frames", type=int, default=0)
    a = ap.parse_args()
    print(json.dumps(evaluate(a.checkpoint, a.root, a.repo_id or f"local/{a.root.rstrip('/').split('/')[-1]}",
                              a.max_frames), indent=1))
