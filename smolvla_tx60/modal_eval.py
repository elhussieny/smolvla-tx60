"""Revision experiments on Modal: x86 CPU latency, deployment-realistic evaluation, held-out loss.

    modal run modal_eval.py::smoke                      # one episode, check that rendering works
    modal run modal_eval.py::latency                    # x86 inference latency, 2 / 4 / 8 cores
    modal run modal_eval.py::evaluate --plan main       # all evaluation conditions (parallel slices)
    modal run modal_eval.py::heldout                    # held-out validation loss of all checkpoints

The checkpoints are read from the private volume `smolvla-tx60` (runs/<run>/checkpoints/<step>/
pretrained_model). CPU functions run on x86-64 containers with a fixed number of physical cores; the
CPU model is reported with every result. Results are written to outputs/revision/.
"""
from __future__ import annotations

import json
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
VOL = "/vol"
OUT = HERE / "outputs" / "revision"
RUNS = {"single": "smolvla_tx60", "frozen300": "smolvla_tx60_multi", "frozen900": "smolvla_tx60_multi900",
        "unfrozen300": "smolvla_tx60_multi_unfrozen"}
TASK_OF = {"single": "single", "frozen300": "multi", "frozen900": "multi", "unfrozen300": "multi"}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libegl1", "libgl1", "libgl1-mesa-dri", "libglib2.0-0")
    .pip_install("lerobot[smolvla,dataset,training]==0.7.0", "mujoco==3.15.0", "imageio[ffmpeg]", "psutil")
    .env({"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "egl", "EGL_PLATFORM": "surfaceless", "HF_HOME": f"{VOL}/hf_cache",
          "PYTHONPATH": "/root/proj/smolvla_tx60"})
    .add_local_dir(HERE.parent / "mujoco" / "staubli_tx60", "/root/proj/mujoco/staubli_tx60")
    .add_local_dir(HERE / "assets", "/root/proj/smolvla_tx60/assets")
)
for f in ["scene.py", "tx60_env.py", "ik.py", "expert.py", "multi_env.py", "eval_cpu.py", "deploy_eval.py",
          "record_dataset.py", "record_multi.py", "heldout_loss.py"]:
    image = image.add_local_file(HERE / f, f"/root/proj/smolvla_tx60/{f}")

volume = modal.Volume.from_name("smolvla-tx60")
app = modal.App("smolvla-tx60-revision", image=image)


def ckpt(run: str, step: str = "last") -> str:
    return f"{VOL}/runs/{RUNS[run]}/checkpoints/{step}/pretrained_model"


def _eval(run, delay, switch, first, n, threads, he=25, rep=0):
    import argparse
    import os
    import tempfile
    os.chdir("/root/proj/smolvla_tx60")
    from deploy_eval import run as run_eval
    out = tempfile.mktemp(suffix=".json")
    a = argparse.Namespace(task=TASK_OF[run], checkpoint=ckpt(run), episodes=n, first=first, delay=delay,
                           switch=switch, he=he, threads=threads, out=out, rep=rep)
    res = run_eval(a)
    res["run"] = run
    return res


@app.function(cpu=4.0, memory=8192, volumes={VOL: volume}, timeout=3 * 3600)
def eval4(run: str, delay: str, switch: str, first: int, n: int, he: int = 25, rep: int = 0) -> dict:
    return _eval(run, delay, switch, first, n, 4, he, rep)


@app.function(cpu=8.0, memory=8192, volumes={VOL: volume}, timeout=3 * 3600)
def eval8(run: str, delay: str, switch: str, first: int, n: int, he: int = 25) -> dict:
    return _eval(run, delay, switch, first, n, 8, he)


def _latency(threads: int, n: int = 40) -> dict:
    import os
    import time
    os.chdir("/root/proj/smolvla_tx60")
    import numpy as np
    import torch
    from deploy_eval import cpu_name, infer, make_env
    from eval_cpu import load_policy
    torch.set_num_threads(threads)
    import subprocess
    info = open("/proc/cpuinfo").read()
    flags = next((l for l in info.splitlines() if l.startswith("flags")), "")
    out = {"cpu": cpu_name(), "threads": threads, "logical_cpus": os.cpu_count(),
           "affinity": len(os.sched_getaffinity(0)), "capability": torch.backends.cpu.get_cpu_capability(),
           "amx": "amx_bf16" in flags, "avx512_bf16": "avx512_bf16" in flags,
           "cpuinfo_head": "\n".join(info.splitlines()[:12]),
           "lscpu": subprocess.run(["sh", "-c", "lscpu 2>/dev/null | head -20"], capture_output=True, text=True).stdout}
    for task, run in (("single", "single"), ("multi", "frozen300")):
        env = make_env(task)
        policy, pre, post = load_policy(ckpt(run), 25)
        obs, info = env.reset(seed=123)
        policy.reset()
        ts = []
        for i in range(n + 3):
            _, t = infer(policy, pre, post, obs, info["task"])
            if i >= 3:
                ts.append(t)
        t0 = time.perf_counter()
        for _ in range(100):
            env.step(env.cmd.copy())
        step_ms = 10 * (time.perf_counter() - t0)
        out[task] = dict(mean=float(np.mean(ts)), p50=float(np.percentile(ts, 50)),
                         p95=float(np.percentile(ts, 95)), max=float(np.max(ts)), env_step_ms=step_ms)
    return out


@app.function(cpu=2.0, memory=8192, volumes={VOL: volume}, timeout=3600)
def lat2() -> dict:
    return _latency(2)


@app.function(cpu=4.0, memory=8192, volumes={VOL: volume}, timeout=3600)
def lat4() -> dict:
    return _latency(4)


@app.function(cpu=8.0, memory=8192, volumes={VOL: volume}, timeout=3600)
def lat8() -> dict:
    return _latency(8)


@app.function(gpu="L4", memory=32768, volumes={VOL: volume}, timeout=3 * 3600)
def heldout_one(run: str, step: str, dataset: str, max_frames: int = 0) -> dict:
    import os
    os.chdir("/root/proj/smolvla_tx60")
    from heldout_loss import evaluate
    return evaluate(ckpt(run, step), f"{VOL}/data/{dataset}", f"local/{dataset}", max_frames=max_frames)


@app.function(cpu=2.0, volumes={VOL: volume}, timeout=900)
def render_test() -> str:
    import os
    os.chdir("/root/proj/smolvla_tx60")
    from deploy_eval import make_env
    env = make_env("multi")
    obs, _ = env.reset(seed=1)
    import numpy as np
    return {k: obs[k] for k in ("observation.images.front", "observation.images.wrist")}


@app.local_entrypoint()
def rtest():
    import numpy as np
    import os
    os.environ.setdefault("MUJOCO_GL", "cgl")
    from deploy_eval import make_env
    remote = render_test.remote()
    obs, _ = make_env("multi").reset(seed=1)
    for k, v in remote.items():
        d = np.abs(v.astype(int) - obs[k].astype(int))
        print(k, "mean abs diff", d.mean(), "max", d.max(), "frac>8", (d > 8).mean())


@app.local_entrypoint()
def smoke():
    r = eval4.remote("single", "fixed:0", "compensated", 0, 1)
    print(json.dumps({k: v for k, v in r.items() if k != "episodes"}, indent=1))
    print(r["episodes"][0])


@app.local_entrypoint()
def latency():
    OUT.mkdir(parents=True, exist_ok=True)
    res = [f.remote() for f in (lat2, lat4, lat8)]
    (OUT / "latency_x86.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


PLANS = {
    # (run, delay, switch, he, cores)
    "sync": [(r, "fixed:0", "compensated", 25, 4) for r in ("single", "frozen300", "frozen900", "unfrozen300")],
    "sweep": [(r, f"fixed:{d}", "compensated", 25, 4) for r in ("single", "frozen300") for d in (5, 10, 15, 20, 25)],
    "naive": [(r, "fixed:20", "naive", 25, 4) for r in ("single", "frozen300")],
    "x86": [(r, "measured", "compensated", 25, 8) for r in ("single", "frozen300")],
    "repeat": [(r, "fixed:0", "compensated", 25, 4, rep) for r in ("frozen300", "unfrozen300") for rep in (1, 2)],
    "repeat900": [("frozen900", "fixed:0", "compensated", 25, 4, rep) for rep in (1, 2)],
    "x86b": [(r, "measured", "compensated", 25, c) for r in ("single", "frozen300") for c in (4, 8)]
    + [(r, f"fixed:{d}", "compensated", 25, 4) for r in ("single", "frozen300") for d in (30, 40)],
}


@app.local_entrypoint()
def evaluate(plan: str = "main", slice_n: int = 10):
    OUT.mkdir(parents=True, exist_ok=True)
    calls = []
    for row in PLANS[plan]:
        run, delay, switch, he, cores = row[:5]
        rep = row[5] if len(row) > 5 else 0
        name = f"{run}__{delay.replace(':', '')}__{switch}__he{he}__c{cores}" + ("_v2" if plan == "x86b" else "") \
            + (f"__rep{rep}" if rep else "")
        if (OUT / f"{name}.json").exists():
            print(f"cached {name}")
            continue
        n_total = 50 if run == "single" else 60
        fn = eval4 if cores == 4 else eval8
        hs = [fn.spawn(run, delay, switch, f, min(slice_n, n_total - f), he, rep) if cores == 4 else
              fn.spawn(run, delay, switch, f, min(slice_n, n_total - f), he) for f in range(0, n_total, slice_n)]
        calls.append((name, hs))
    for name, hs in calls:
        parts = [h.get() for h in hs]
        res = {k: v for k, v in parts[0].items() if k != "episodes"}
        res["episodes"] = sorted([e for p in parts for e in p["episodes"]], key=lambda e: e["episode"])
        res["cpus_seen"] = sorted({p["cpu"] for p in parts})
        (OUT / f"{name}.json").write_text(json.dumps(res, indent=1))
        k = sum(e["success"] for e in res["episodes"])
        print(f"{name}: {k}/{len(res['episodes'])}  cpus {res['cpus_seen']}", flush=True)


@app.function(cpu=4.0, memory=8192, volumes={VOL: volume}, timeout=3600)
def record_heldout(task: str) -> str:
    import os
    import subprocess
    os.chdir("/root/proj/smolvla_tx60")
    if task == "single":
        cmd = ["python", "record_dataset.py", "--episodes", "50", "--seed", "3000000", "--n_videos", "0",
               "--root", f"{VOL}/data/tx60_pick_place_heldout", "--overwrite"]
    else:
        cmd = ["python", "record_multi.py", "--episodes", "60", "--seed", "3100000", "--n_videos", "0",
               "--root", f"{VOL}/data/tx60_multi_heldout", "--overwrite"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    volume.commit()
    return r.stdout[-400:] + r.stderr[-400:]


@app.local_entrypoint()
def record():
    hs = [record_heldout.spawn(t) for t in ("single", "multi")]
    for h in hs:
        print(h.get())


@app.function(cpu=8.0, memory=16384, volumes={VOL: volume}, timeout=4 * 3600)
def heldout_cpu(run: str, step: str, dataset: str, max_frames: int = 600) -> dict:
    import os
    import torch
    torch.set_num_threads(8)
    os.chdir("/root/proj/smolvla_tx60")
    from heldout_loss import evaluate
    return evaluate(ckpt(run, step), f"{VOL}/data/{dataset}", f"local/{dataset}", max_frames=max_frames,
                    batch_size=25, act_every=4)


@app.local_entrypoint()
def heldout_c(max_frames: int = 600):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("single", "015000", d) for d in ("tx60_pick_place_heldout", "tx60_pick_place")]
    for run, last in {"frozen300": 20000, "unfrozen300": 20000, "frozen900": 30000}.items():
        for s in range(5000, last + 1, 5000):
            for d in ("tx60_multi_heldout", "tx60_multi900" if run == "frozen900" else "tx60_multi"):
                jobs.append((run, f"{s:06d}", d))
    hs = [(j, heldout_cpu.spawn(*j, max_frames=max_frames)) for j in jobs]
    res = []
    for j, h in hs:
        try:
            r = h.get()
        except Exception as e:  # noqa: BLE001
            print("FAILED", j, e, flush=True)
            continue
        r.update(run=j[0], step=int(j[1]), dataset=j[2])
        res.append(r)
        print(j, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
        (OUT / "heldout_loss.json").write_text(json.dumps(res, indent=1))


@app.local_entrypoint()
def heldout(max_frames: int = 0):
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [("single", s, "tx60_pick_place_heldout") for s in ("005000", "010000", "015000")]
    jobs += [("single", s, "tx60_pick_place") for s in ("005000", "010000", "015000")]
    multi_steps = {"frozen300": 20000, "unfrozen300": 20000, "frozen900": 30000}
    for run, last in multi_steps.items():
        for s in range(2500, last + 1, 2500):
            jobs.append((run, f"{s:06d}", "tx60_multi_heldout"))
            jobs.append((run, f"{s:06d}", "tx60_multi"))   # training-set loss, same procedure
    hs = [(j, heldout_one.spawn(*j, max_frames=max_frames)) for j in jobs]
    res = []
    for j, h in hs:
        r = h.get()
        r.update(run=j[0], step=int(j[1]), dataset=j[2])
        res.append(r)
        print(j, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    (OUT / "heldout_loss.json").write_text(json.dumps(res, indent=1))


@app.local_entrypoint()
def heldout_test():
    print(heldout_one.remote("frozen300", "020000", "tx60_multi_heldout", max_frames=128))
