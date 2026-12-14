# SmolVLA on a Stäubli TX60: MuJoCo pick-and-place, end to end

A minimal pipeline that records scripted demonstrations of an industrial pick-and-place task with
the Stäubli TX60 in MuJoCo, fine-tunes **SmolVLA** (`lerobot/smolvla_base`, LeRobot **0.7.0**) on
them, and evaluates the policy **on CPU**.

Task: *"pick the part and place it in the bin"*. A 40 mm cube sits on a fixture plate; an open bin
is 300 mm away. The part pose is randomised on every reset.

| front camera | wrist camera |
|---|---|
| fixed, 256×256 | on the gripper, 256×256 |

Sample demonstrations: `outputs/sample_episodes/episode_00{0,1,2}.mp4` (front | wrist).

```
smolvla_tx60/
  assets/scene_pick_place.xml   table, fixture, part, bin, front camera; <include>s ../mujoco/staubli_tx60/tx60.xml (unchanged)
  assets/gripper.xml            2-finger parallel gripper, 1 position actuator, wrist camera
  scene.py                      attaches the gripper to link_6 (MjSpec), TX60 limits/speeds, servo gains
  tx60_env.py                   gym-style env: reset(seed) / step(action) / render()
  ik.py                         damped-least-squares IK on the flange site
  expert.py                     scripted expert + success-rate check
  record_dataset.py             expert demos -> local LeRobot dataset (+ 3 sample videos)
  train/train_smoke_cpu.sh      200-step CPU smoke test
  train/train_gpu.sh            full fine-tune on a local NVIDIA GPU (>= 24 GB)
  train/train_gpu_16gb.sh       same recipe on a 16 GB GPU (batch 8 x 4 grad accumulation)
  train/lerobot_train_fp32.py    lerobot-train with the policy cast to float32 (see "CPU and bfloat16")
  train/plot_loss.py            loss curve from a training log
  train_colab.ipynb             full fine-tune on Colab (dataset via Google Drive)
  modal_app.py                  full fine-tune on a Modal cloud GPU (dataset via a private Modal Volume)
  fetch_checkpoint.py           chunked, checksum-verified checkpoint download from the Modal volume
  eval_cpu.py                   CPU evaluation with action chunking, latency, videos
  tests/test_env.py             unit tests
  data/tx60_pick_place/         the recorded dataset (200 episodes, 134 MB)
  outputs/                      logs, sample videos, eval results
```

## 0. Setup

```bash
conda create -n smolvla python=3.12 -y && conda activate smolvla
cd smolvla_tx60
pip install -r requirements.txt     # lerobot[smolvla,dataset,training]==0.7.0, mujoco==3.15.0, ...
```

Tested with Python 3.12, lerobot 0.7.0, torch 2.15.0, transformers 5.22.2, mujoco 3.15.0 on an
Apple M3 Pro (11 physical cores, macOS, CPU only). The first training/eval run downloads
`lerobot/smolvla_base` (~1.8 GB) and the SmolVLM2 tokenizer.

## 1. Scene

```bash
python scene.py           # compiles the model, writes build/tx60_pick_place.xml
python -m mujoco.viewer --mjcf=build/tx60_pick_place.xml   # macOS: mjpython -m mujoco.viewer ...
```

* The arm is your **unmodified** `mujoco/staubli_tx60/tx60.xml` (via `<include>`). Its joint ranges
  already equal the TX60 data sheet (A1 ±180°, A2 ±127.5°, A3 ±142.5°, A4 ±270°, A5 +132.5/−122.5°,
  A6 ±270°), reach is 670 mm to the flange, zero pose = candle.
* Gripper: palm + 2 fingers on slide joints, one `position` actuator (kp 2000, ±40 N) on the left
  finger, the right finger mirrored by an equality constraint. Opening 0–80 mm. Attached at the
  flange (link_6 frame, approach = joint_6 axis) by `scene.py`, because MJCF cannot add children to a
  body that is defined in an included file.
* Servo gains: the original gains (kp 1500/1500/800/150/150/50) are kept for A1–A3; the wrist gains
  are doubled in the compiled model (300/300/150, kv 10/10/4) to carry the 0.45 kg gripper. Steady-
  state tracking error at the home pose: < 0.001°.
* Timestep 2 ms, `implicitfast`, elliptic friction cones. Table top at z = 0.20 m, fixture at
  (0.45, −0.15) m, bin centre at (0.45, +0.15) m (300 mm apart), inner 140×140 mm, walls 85 mm high (75 mm above the bin floor).

## 2. Environment (`tx60_env.py`)

| | |
|---|---|
| observation | `observation.images.front`, `observation.images.wrist`: uint8 256×256×3; `observation.state`: float32 [6 joint angles (rad), gripper opening (m)] |
| action | float32 (7,): absolute targets for joints 1–6 (rad) + gripper opening (m) |
| clipping | to the TX60 joint limits above, gripper to [0, 0.08] m |
| rate limit | commanded targets move at most 435/410/540/995/1065/1445 °/s (TX60 max speeds), gripper 0.15 m/s |
| control rate | 20 Hz, 25 physics substeps of 2 ms |
| reset | part at fixture centre ±50 mm (x, y), yaw ±30°, seeded |
| success | part inside the bin walls, below the rim, at rest (<5 cm/s), gripper open > 50 mm and not touching the part; the episode terminates on success |
| cap | 20 s (400 steps), then `truncated=True` |
| task | `"pick the part and place it in the bin"` |

```python
from tx60_env import TX60PickPlaceEnv
env = TX60PickPlaceEnv()
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(obs["observation.state"])
```

## 3. Expert and dataset

```bash
python expert.py --episodes 50                 # success-rate check
python record_dataset.py --episodes 200        # -> data/tx60_pick_place + outputs/sample_episodes/*.mp4
```

The expert plans TCP waypoints (approach 100 mm above the part → descend → close → lift 160 mm →
over the bin → lower → release → retreat) with min-jerk timing and solves damped-least-squares IK on
the flange site every control step. The grasp yaw follows the part yaw. Noise per episode (Gaussian σ): 2 mm
grasp point, 8 mm drop point, 10 mm hover/lift heights; segment durations ±15 % (uniform); plus
0.1° (σ) joint noise per step.

**Measured:**

| | result |
|---|---|
| expert success, 50 test resets (seeds 10000–10049) | **50/50 = 100 %**, mean episode 6.8 s |
| recording | 200/200 attempts successful, **200 episodes, 27 400 frames**, 134 MB, 18 min |

Dataset (LeRobot v0.7.0 format, local only, `repo_id=local/tx60_pick_place`, fps 20):
`observation.images.front` and `observation.images.wrist` (video, AV1, 256×256×3),
`observation.state` (7), `action` (7), and the task string per frame. Nothing is pushed to the Hub.

## 4. Fine-tuning SmolVLA

`smolvla_base` expects cameras named `observation.images.camera1/2/3`; the dataset keeps `front` and
`wrist`, and `--rename_map` maps them to `camera1` / `camera2` (the docs' recommended way). The
7-D state and action are handled by SmolVLA's padding to `max_state_dim = max_action_dim = 32`;
the action head output is set to 7 from the dataset.

**(a) Local GPU** (bf16, plain `lerobot-train`):

```bash
bash train/train_gpu.sh            # = lerobot-train --policy.path=lerobot/smolvla_base --policy.device=cuda \
                                   #   --dataset.repo_id=local/tx60_pick_place --dataset.root=data/tx60_pick_place \
                                   #   --rename_map='{"observation.images.front": "observation.images.camera1",
                                   #                  "observation.images.wrist": "observation.images.camera2"}' \
                                   #   --batch_size=32 --steps=15000 --policy.scheduler_warmup_steps=1000 \
                                   #   --policy.scheduler_decay_steps=15000 --log_freq=100 --save_freq=5000 \
                                   #   --policy.push_to_hub=false --output_dir=$HOME/smolvla_tx60_runs/smolvla_tx60_gpu
python train/plot_loss.py <your log> --log_freq 100   # loss curve
```

Defaults for this small dataset: batch 32, 15 k steps (≈ 18 epochs), lr 1e-4 with 1 k warm-up and
cosine decay, frozen vision encoder, trained action expert + state projection (SmolVLA's
fine-tuning defaults). Not timed here; the SmolVLA docs quote ~4 h for 20 k steps at batch 64 on
one A100, so expect roughly 1.5–2 h for these settings. Loss is printed every 100 steps;
add `--wandb.enable=true` or `--trackio.enable=true` for curves.

**(a') 16 GB GPU** (e.g. Quadro RTX 5000, RTX 5000 Ada Laptop, RTX 4080, T4):

```bash
bash train/train_gpu_16gb.sh                 # batch 8 x 4 accumulation = effective 32, 15k updates
BATCH=4 ACCUM=8 bash train/train_gpu_16gb.sh # if CUDA runs out of memory
python train/plot_loss.py ~/smolvla_tx60_runs/smolvla_tx60_gpu16.log --log_freq 400
```

Runs through `train/lerobot_train_fp32.py`: on pre-Ampere GPUs (compute capability < 8, e.g. the
Turing Quadro RTX 5000 and T4) SmolVLA's hard-coded bf16 VLM is cast to float32; on Ampere or newer
nothing changes. LeRobot 0.7.0 counts `--steps`, the LR schedule, `log_freq` and `save_freq` in
**micro-batches**, so the script multiplies them by `ACCUM`. The accumulation path was checked here
on CPU (effective batch 2 x 2 = 4, finite loss); it has not been timed on a 16 GB GPU.

**(b) Colab:**

1. On your machine: `cd data && zip -r tx60_pick_place.zip tx60_pick_place`, then upload the zip to
   Google Drive as `MyDrive/smolvla_tx60/tx60_pick_place.zip`.
2. Open `train_colab.ipynb` in Colab (File → Upload notebook), Runtime → Change runtime type → GPU.
3. Run all cells. The notebook installs LeRobot 0.7.0, unzips the dataset, picks batch/accumulation
   from GPU memory (A100: 32x1, L4: 16x2, T4: 8x4, always effective 32) and casts to float32 on a T4.
   Checkpoints are written straight to `MyDrive/smolvla_tx60/runs/smolvla_tx60/` and the log to
   `MyDrive/smolvla_tx60/train.log`.
4. If the session disconnects: re-run install, mount/unzip and the `%%writefile` cell, then the
   *Resume* cell (`--resume=true`, continues from the last checkpoint, saved every 5 k updates).
   A free T4 in float32 is slow; set `UPDATES = 8000` if needed.
5. Download `runs/smolvla_tx60/checkpoints/last/pretrained_model` and run `eval_cpu.py` on it.

**(b') Modal** (`pip install modal`, then `modal setup` once to log in):

```bash
modal run --detach modal_app.py                       # uploads the dataset once, trains on an A100-40GB
modal run --detach modal_app.py --gpu L4 --updates 8000
modal run --detach modal_app.py --resume              # continue from the last checkpoint
modal app logs smolvla-tx60                           # follow the training log
modal volume get smolvla-tx60 runs/smolvla_tx60/checkpoints/last/pretrained_model ~/smolvla_tx60_runs/modal
```

The dataset goes to a private Modal Volume `smolvla-tx60` (not the Hugging Face Hub); checkpoints
(every 5 k updates) and `runs/train.log` are written there too. `--detach` keeps the job running
after the terminal or laptop is closed. Same recipe as the other scripts (effective batch 32).

Observed on this run: after ~1 h the local client failed with `AuthError: Jwt is expired` and the app
stopped at step 10 679 despite `--detach`; `--resume` continued from the 10 k checkpoint. On a slow or
flaky connection, download the checkpoint in verified 50 MB parts instead of with `modal volume get`:

```bash
modal run modal_app.py::split_for_download --ckpt runs/smolvla_tx60/checkpoints/015000/pretrained_model
python fetch_checkpoint.py ~/smolvla_tx60_runs/modal/pretrained_model
```

**(c) CPU smoke test** (proves the pipeline runs; not a useful policy):

```bash
bash train/train_smoke_cpu.sh      # 200 steps, batch 4, CPU
```

Measured on the M3 Pro: **2.9 s/step, 200 steps in 9.6 min, loss 1.63 → 0.55**
(`outputs/train_smoke_cpu.log`, `outputs/train_smoke_cpu.png`).

Checkpoints are ~2.4 GB per run, so they are written to `~/smolvla_tx60_runs/` (outside this
iCloud-synced folder). Override with `SMOLVLA_RUNS=/path`.

## 5. CPU evaluation

```bash
python eval_cpu.py --checkpoint ~/smolvla_tx60_runs/modal/pretrained_model --episodes 50 --threads 5
```

* `device="cpu"`, `torch.set_num_threads(<physical cores>)` (override with `--threads`), policy in float32.
* Action chunking: the policy predicts 50 actions (2.5 s); the first `--n_action_steps` (default 25,
  1.25 s) are executed before the next query.
* 50 episodes with random seeds (or `--seed N`); the scripted expert is run on the same seeds.
* Writes `outputs/eval/eval_summary.json`, `eval_episodes.json` and videos of 3 successes and
  3 failures (`outputs/eval/videos/`).

**Measured** on the M3 Pro, 50 random seeds (1055397–1055446), 25 actions executed per chunk:

| | success | mean episode time | latency |
|---|---|---|---|
| **SmolVLA, 15 k steps on Modal A100** (`outputs/eval_modal15k/`), CPU inference, 5 threads | **100 %** (50/50) | **6.68 s** (5.95–7.50) | **934 ms per chunk** (p50 926, p95 1002) |
| SmolVLA, 200-step CPU smoke run (`outputs/eval_smoke/`), CPU inference, 11 threads | 0 % (0/50) | 20.0 s (timeout) | 1076 ms per chunk (p50 1078, p95 1157) |
| scripted expert (same seeds) | 100 % (50/50) | 6.85 s | 0.07 ms per step (IK) |

The fully trained policy matches the privileged expert on these seeds, and finishes slightly
faster (6.68 s against 6.85 s). The episodes are drawn from the same randomisation as the training data
(part ±50 mm, yaw ±30°, same scene), so this is an in-distribution result; see the limitations.
Videos: `outputs/eval_modal15k/videos/success_*.mp4` (there are no failures to show).

The 200-step smoke checkpoint (800 samples, 3 % of one epoch) learned the motion pattern but did not
grasp accurately (`outputs/eval_smoke/videos/failure_*.mp4`).

Latency: ~0.93 s per 50-action chunk on CPU with 5 threads, i.e. one query every 25 control steps
(1.25 s) is real-time at 20 Hz. With 11 threads a chunk took ~1.0–1.08 s on this machine.

**Full training run used for the table** (`modal_app.py`): A100-40GB, bf16, batch 32, 15 000 steps,
loss 2.16 (step 100) → 0.38 (1 k) → 0.30 (5 k) → 0.28 (10 k) → **0.27** (15 k), ~1 h 10 min of
training (0.27 s/step). Curve: `outputs/train_modal.png`; logs: `outputs/modal_train.log` (steps
0–10 679) and `outputs/modal_resume.log` (resumed from the 10 k checkpoint, see below).

## 6. Robustness under distribution shift

```bash
python robustness_eval.py --preview                                   # one image per condition
python robustness_eval.py --checkpoint ~/smolvla_tx60_runs/modal/pretrained_model --episodes 30
```

One factor is changed at a time on a copy of the model (`ShiftedEnv`; the training env and XML are
unchanged), 30 episodes per condition on the same seeds (1055397–1055426), CPU inference, 25 actions
per chunk. Results are cached per condition in `outputs/robustness/<condition>/` with 2 success and
2 failure videos each; summary in `outputs/robustness/summary.md` and `robustness.png`.

| condition | change | success | 95% CI | mean time (successes) |
|---|---|---|---|---|
| nominal | training distribution | 30/30 (100 %) | 89-100 % | 6.70 s |
| pos_ood | part offset 50-80 mm (training: <= 50 mm) | 25/30 (83 %) | 66-93 % | 6.86 s |
| yaw_ood | part yaw 30-45 deg (training: <= 30 deg) | 30/30 (100 %) | 89-100 % | 6.71 s |
| part_30mm | 30 mm cube (training: 40 mm) | 30/30 (100 %) | 89-100 % | 7.09 s |
| part_50mm | 50 mm cube (training: 40 mm) | 30/30 (100 %) | 89-100 % | 6.73 s |
| bin_shift | bin moved 100 mm in +y | 0/30 (0 %) | 0-11 % | - |
| light_dim | all lights x0.45 | 29/30 (97 %) | 83-99 % | 6.56 s |
| light_bright | all lights x1.6 | 30/30 (100 %) | 89-100 % | 6.70 s |
| light_side | main light from the side (shadows move) | 24/30 (80 %) | 63-90 % | 6.92 s |
| part_green | green part (training: red) | 30/30 (100 %) | 89-100 % | 7.06 s |
| table_dark | dark table top | 29/30 (97 %) | 83-99 % | 6.66 s |
| cam_shift | front camera moved 3 cm (x, y, -z) and turned 3 deg | 19/30 (63 %) | 46-78 % | 7.19 s |
| distractors | 2 extra cubes (yellow, green) on the table | 15/30 (50 %) | 33-67 % | 7.27 s |

* Holds up: part yaw 30–45°, 30 mm and 50 mm parts, a green part, brighter or dimmer light, a dark table.
* Degrades: part offsets beyond the training range (83 %) and light from the side (80 %).
* Fails: moving the front camera by 3 cm / 3° (63 %), two distractor cubes (50 %), and moving the bin
  100 mm (**0 %**: the policy releases where the bin was during training; it never saw the bin move).
* These are single-factor shifts of a policy trained on one fixed scene; adding the varied factors to
  the demonstrations (domain randomisation) is the obvious next step.

## Demo video

`outputs/smolvla_tx60_demo.mp4` (2 min 24 s, 1280×720): robot and specs, task, what a VLA is,
demonstrations, training, CPU inference, robustness with failure cases. Rebuild with

```bash
cd video
python segments_static.py                 # cover, robot, cell, vla, demos, training
python segments_policy.py --threads 5     # inference, results, robustness chart and clip grids
python -c "import json,sys; sys.path.insert(0,'.'); from segments_static import seg_closing; from vcommon import HERE; seg_closing(HERE/'build'/'closing.mp4', json.load(open('../outputs/robustness/summary.json')))"
python assemble.py                        # fades + background music (synthesised in music.py)
```

## Tests

```bash
pytest -q tests        # 8 tests, ~8 s
```

reset/step shapes and dtypes; reset randomisation and seeding; joint-limit clipping (and that the
model's joint ranges equal the TX60 limits); speed limiting per joint and gripper; success detection
(in bin, moving, outside, not released); the 20 s cap; dataset schema of a freshly written dataset
and of `data/tx60_pick_place`.

## Where LeRobot 0.7.0 differs from the original plan

1. `pip install "lerobot[smolvla]"` does not include the dataset or training code; the extras
   `dataset` and `training` are needed: `lerobot[smolvla,dataset,training]`. This needs
   `huggingface-hub >= 1.31`, which conflicts with transformers 4.x, hence a separate conda env.
2. `--policy.push_to_hub` defaults to `true`; all commands pass `--policy.push_to_hub=false`.
   A local dataset is passed with `--dataset.root` (plus any `--dataset.repo_id`).
3. Camera names: `smolvla_base` expects `camera1/2/3`; we keep `front`/`wrist` in the dataset and use
   `--rename_map`. The rename is stored in the checkpoint's preprocessor, so `eval_cpu.py` can feed
   `front`/`wrist` directly.
4. **CPU and bfloat16:** SmolVLA loads its SmolVLM2 backbone with a hard-coded `torch_dtype="bfloat16"`
   and ignores `--policy.dtype`. On this CPU, bf16 made a training step take **81 s** (only one core
   busy); in float32 it takes **2.9 s**. `train/lerobot_train_fp32.py` is `lerobot-train` with the policy
   cast to float32 after it is built, and `eval_cpu.py` casts to float32 for inference. GPU training is
   unaffected (plain `lerobot-train`, bf16).
5. Evaluation: `lerobot-eval` only supports LeRobot's registered gym envs, and `lerobot-rollout`
   drives real robots, so `eval_cpu.py` loads the policy with `SmolVLAPolicy.from_pretrained` +
   `make_pre_post_processors` and runs the MuJoCo env itself.

## Known limitations

1. **Narrow training distribution.** The 100 % is in-distribution. Under single-factor shifts the
   policy fails when the bin moves (0 %), with distractors (50 %) and a moved camera (63 %); see section 6.
2. The checkpoint's `config.json` still lists `smolvla_base`'s input features
   (`observation.state` of size 6 and a `camera3`), because LeRobot keeps the pretrained input
   features when fine-tuning from `--policy.path`. Training and inference work regardless (the state
   is padded to 32 and the absent camera is skipped), but the stored shape is misleading.
3. The expert is privileged: it reads the true part pose from the simulator, while the policy must
   infer it from the images. Here the policy still matched it (50/50).
4. The grasp is a rigid parallel-jaw contact model with high friction; no slip, deformation or
   gripper compliance. The part is always a red 40 mm cube on the same fixture and bin, with fixed
   lighting and cameras: no visual domain randomisation, so sim-to-real transfer is not addressed.
5. The wrist servo gains are raised over the original model (for the gripper's mass). The real TX60
   is driven by its CS9 controller; the position servos here only approximate it.
6. CPU latency (~1 s per chunk) means the policy reacts to the scene only every 1.25 s; lower
   `--n_action_steps` for more reactive control at a higher CPU cost.

## 7. Revision experiments (latency, x86, grounding, held-out loss)

Run on Modal CPU containers (x86-64, AMD EPYC) from the checkpoints on the volume; results in
`outputs/revision/`, figures and every number of the revised paper from
`paper_discover/make_figures_revision.py` (-> `paper_discover/revision_numbers.txt`).

```bash
modal run modal_eval.py::latency                      # inference time per chunk with 2 / 4 / 8 x86 cores
modal run modal_eval.py::evaluate --plan sync         # synchronous re-evaluation, seeded noise, outcome categories
modal run modal_eval.py::evaluate --plan sweep        # asynchronous execution, fixed delay 0.25-1.25 s
modal run modal_eval.py::evaluate --plan naive        # naive chunk switching at 1 s delay
modal run modal_eval.py::evaluate --plan x86b         # latency in the loop (4 / 8 cores) and 1.5 / 2.0 s delays
modal run modal_eval.py::evaluate --plan repeat       # two more evaluations with other noise seeds
modal run modal_eval.py::evaluate --plan repeat900
modal run modal_eval.py::record                       # held-out demonstrations (seeds 3000000 / 3100000)
modal run modal_eval.py::heldout_c                    # held-out and training-set loss of all checkpoints
python deploy_eval.py --task single --checkpoint CKPT --delay measured --out r.json   # same, locally
```

`deploy_eval.py` models asynchronous execution exactly: a query at step k uses the observation of step k,
its chunk arrives d steps later while the arm continues the previous chunk, and the new chunk is started at
the number of actions executed since the query (time-aligned) or at index 0 (naive).
