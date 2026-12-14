# SmolVLA on a simulated Stäubli TX60: CPU deployment benchmark

Code accompanying "Fine tuning a small vision language action model for industrial pick and place on a
laptop CPU with a simulated Stäubli TX60 robot" (Discover Robotics). See `smolvla_tx60/README.md` for
setup, recording, training, evaluation, and the revision experiments (`deploy_eval.py`, `modal_eval.py`,
`heldout_loss.py`). The arm model in `mujoco/staubli_tx60` is generated from the ROS-Industrial
`staubli_tx60_support` package (Apache-2.0).

Datasets and fine-tuned checkpoints: see the DOI in the paper's data availability statement. The
datasets can also be regenerated exactly from the seeds with `record_dataset.py` / `record_multi.py`.
