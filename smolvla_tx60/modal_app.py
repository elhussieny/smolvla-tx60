"""Fine-tune SmolVLA on the TX60 dataset on a Modal cloud GPU.

One-time:   pip install modal && modal setup          (opens the browser to log in)
Train:      modal run --detach modal_app.py            (A100-40GB, 15k updates, effective batch 32)
            modal run --detach modal_app.py --gpu L4 --updates 8000
            modal run --detach modal_app.py --dataset tx60_multi --updates 20000   (three-object task)
Robust:     modal run modal_app.py --dataset tx60_multi900 --upload-only, then modal deploy modal_app.py
            and python modal_launch.py --dataset tx60_multi900 --updates 30000 (runs independently of
            this laptop and resumes from the last checkpoint after a Modal restart)
Resume:     modal run --detach modal_app.py --resume
Watch:      modal app logs smolvla-tx60                (or the URL printed by `modal run`)
Loss:       modal volume get smolvla-tx60 runs/train.log outputs/modal_train.log
Download:   modal volume get smolvla-tx60 runs/smolvla_tx60/checkpoints/last/pretrained_model \
                ~/smolvla_tx60_runs/modal
Evaluate:   python eval_cpu.py --checkpoint ~/smolvla_tx60_runs/modal/pretrained_model --episodes 50

`--detach` keeps the job running after you close the terminal or the laptop. The dataset is uploaded
once (as one zip) to a private Modal Volume (`smolvla-tx60`, not the Hugging Face Hub); checkpoints and the log are
written to the same volume.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
APP_NAME = "smolvla-tx60"
VOL = "/vol"
RUNS = f"{VOL}/runs"
DEFAULT_DS = "tx60_pick_place"


def paths(ds: str, unfreeze: bool = False) -> dict:
    """Volume paths for a dataset name; the original single-cube run keeps its old paths.
    unfreeze=True (VLM + vision encoder trained too) gets its own run folder and log."""
    default = ds == DEFAULT_DS and not unfreeze
    sfx = "_unfrozen" if unfreeze else ""
    return dict(data=f"{VOL}/data/{ds}", zip=f"{VOL}/data/{ds}.zip", repo_id=f"local/{ds}",
                out=f"{RUNS}/smolvla_tx60" if default else f"{RUNS}/smolvla_{ds}{sfx}",
                log=f"{RUNS}/train.log" if default else f"{RUNS}/train_{ds}{sfx}.log",
                job="smolvla_tx60" if default else f"smolvla_{ds}{sfx}")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "git")
    .pip_install("lerobot[smolvla,dataset,training]==0.7.0")
    .env({"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HOME": f"{VOL}/hf_cache"})
    .add_local_file(HERE / "train" / "lerobot_train_fp32.py", "/root/lerobot_train_fp32.py")
)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)
app = modal.App(APP_NAME, image=image)


def _run(args: list[str], log_path: str) -> None:
    """Run a command, stream its output to the Modal logs and append it to log_path."""
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as log:
        p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        try:
            for line in p.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except BaseException:
            # cancellation or failure of this function: stop the training process too, otherwise it
            # keeps running in the (reused) container next to the next run
            p.terminate()
            try:
                p.wait(timeout=30)
            except subprocess.TimeoutExpired:
                p.kill()
            raise
    if p.wait():
        raise RuntimeError(f"training failed with exit code {p.returncode}")


@app.function(gpu="A100-40GB", volumes={VOL: volume}, timeout=24 * 3600)
def train(updates: int = 15000, resume: bool = False, dataset: str = DEFAULT_DS, unfreeze: bool = False) -> str:
    import shutil

    import torch

    P = paths(dataset, unfreeze)
    OUT = P["out"]
    _unpack_dataset(dataset)
    props = torch.cuda.get_device_properties(0)
    mem_gb = props.total_memory / 2**30
    batch, accum = (32, 1) if mem_gb > 30 else (16, 2) if mem_gb > 20 else (8, 4)  # effective 32
    steps = updates * accum  # LeRobot 0.7.0 counts steps / schedule / log / save in micro-batches
    print(f"{props.name}, {mem_gb:.0f} GB, sm_{props.major}{props.minor}: batch {batch} x accum {accum}, "
          f"{updates} updates = {steps} micro-steps, {'bf16' if props.major >= 8 else 'float32'}", flush=True)
    log = P["log"]
    cfg = Path(OUT) / "checkpoints" / "last" / "pretrained_model" / "train_config.json"

    # Never delete a run that has a checkpoint: Modal retries this function after a pre-emption with the
    # same arguments, so the retry must continue the run, not restart it. Use clear_run (or
    # `modal_launch.py --fresh`) to start over deliberately.
    if resume and not cfg.exists():
        raise FileNotFoundError(f"nothing to resume: {cfg} not found")
    if cfg.exists():
        print(f"checkpoint found, resuming: {cfg}", flush=True)
        args = ["python", "/root/lerobot_train_fp32.py", "--resume=true", f"--config_path={cfg}"]
    else:
        shutil.rmtree(OUT, ignore_errors=True)  # no checkpoint yet: nothing to lose
        args = [
            "python", "/root/lerobot_train_fp32.py",
            "--policy.path=lerobot/smolvla_base",
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            f"--dataset.repo_id={P['repo_id']}",
            f"--dataset.root={P['data']}",
            '--rename_map={"observation.images.front": "observation.images.camera1", '
            '"observation.images.wrist": "observation.images.camera2"}',
            f"--batch_size={batch}",
            f"--accelerator.gradient_accumulation.steps={accum}",
            f"--steps={steps}",
            f"--policy.scheduler_warmup_steps={1000 * accum}",
            f"--policy.scheduler_decay_steps={steps}",
            "--num_workers=8",
            f"--log_freq={100 * accum}",
            f"--save_freq={2500 * accum}",
            "--trackio.enable=false",
            f"--output_dir={OUT}",
            f"--job_name={P['job']}",
        ]
        if unfreeze:  # fine-tune the vision encoder and the VLM too (LeRobot default: action expert only)
            args += ["--policy.freeze_vision_encoder=false", "--policy.train_expert_only=false"]
    print("command:", " ".join(args), flush=True)
    import threading
    stop = threading.Event()

    def _periodic_commit():  # persist checkpoints even if the container is killed abruptly
        while not stop.wait(300):
            try:
                volume.commit()
            except Exception as e:  # noqa: BLE001
                print(f"background commit failed: {e}", flush=True)

    threading.Thread(target=_periodic_commit, daemon=True).start()
    try:
        _run(args, log)
    finally:
        stop.set()
        volume.commit()
    return f"{OUT}/checkpoints/last/pretrained_model"


@app.function(volumes={VOL: volume}, timeout=600)
def clear_run(dataset: str = DEFAULT_DS, unfreeze: bool = False) -> str:
    """Delete a run's output folder and log so that the next train() starts from scratch."""
    import shutil
    P = paths(dataset, unfreeze)
    shutil.rmtree(P["out"], ignore_errors=True)
    Path(P["log"]).unlink(missing_ok=True)
    volume.commit()
    return P["out"]


def _unpack_dataset(ds: str) -> None:
    """Unzip /vol/data/<ds>.zip on the volume (once per uploaded zip)."""
    import shutil
    import zipfile
    P = paths(ds)
    zp = Path(P["zip"])
    marker = Path(P["data"], ".unpacked_from")
    stamp = str(zp.stat().st_mtime) if zp.exists() else ""
    if Path(P["data"], "meta", "info.json").exists() and (not zp.exists() or
                                                         (marker.exists() and marker.read_text() == stamp)):
        return
    if not zp.exists():
        raise FileNotFoundError(f"{zp} not on the volume; run without --skip-upload")
    print(f"unzipping {zp} ...", flush=True)
    shutil.rmtree(P["data"], ignore_errors=True)
    with zipfile.ZipFile(zp) as z:
        z.extractall(f"{VOL}/data")
    marker.write_text(stamp)
    volume.commit()


def _upload_dataset(force: bool, ds: str = DEFAULT_DS) -> None:
    """Upload the dataset as ONE zip file (much more robust on slow / high-latency links than
    uploading the folder file by file); it is unzipped on the volume by the training function."""
    import zipfile
    local = HERE / "data" / ds
    zp = HERE / "data" / f"{ds}.zip"
    if not (local / "meta" / "info.json").exists() and not zp.exists():
        raise SystemExit(f"dataset not found at {local}; record it first")
    stale = zp.exists() and (local / "meta" / "info.json").exists() and \
        (local / "meta" / "info.json").stat().st_mtime > zp.stat().st_mtime
    if not zp.exists() or stale:
        force = True
        print(f"zipping {local} ...")
        with zipfile.ZipFile(zp, "w", zipfile.ZIP_STORED) as z:
            for f in sorted(local.rglob("*")):
                if f.is_file() and f.name != ".DS_Store":
                    z.write(f, f.relative_to(local.parent))
    try:
        present = any(e.path.endswith(f"{ds}.zip") for e in volume.listdir("data"))
    except Exception:  # noqa: BLE001  (directory does not exist yet)
        present = False
    if present and not force:
        print("dataset zip already on the volume (use --reupload to replace it)")
        return
    mb = zp.stat().st_size / 2**20
    print(f"uploading {zp.name} ({mb:.0f} MB) to volume {APP_NAME}:/data/ ... "
          f"(or do it by hand with progress: modal volume put -f {APP_NAME} {zp} /data/{ds}.zip)")
    with volume.batch_upload(force=True) as batch:
        batch.put_file(str(zp), f"/data/{ds}.zip")
    print("upload done")


@app.local_entrypoint()
def main(gpu: str = "A100-40GB", updates: int = 15000, resume: bool = False, reupload: bool = False,
         skip_upload: bool = False, dataset: str = DEFAULT_DS, upload_only: bool = False):
    if not skip_upload:
        _upload_dataset(force=reupload, ds=dataset)
    if upload_only:  # then start training with: python modal_launch.py --dataset <ds> --updates N
        print(f"dataset {dataset} is on the volume; start training with modal_launch.py")
        return
    ckpt = train.with_options(gpu=gpu).remote(updates=updates, resume=resume, dataset=dataset)
    print(f"done; checkpoint on volume {APP_NAME}: {ckpt.removeprefix(VOL + '/')}")
    print(f"download: modal volume get {APP_NAME} {ckpt.removeprefix(VOL + '/')} ~/smolvla_tx60_runs/modal")


@app.function(volumes={VOL: volume}, timeout=1800)
def split_for_download(ckpt: str = "runs/smolvla_tx60/checkpoints/last/pretrained_model", part_mb: int = 50) -> dict:
    """CPU-only helper: split a checkpoint's files into part_mb chunks under runs/download/ so that
    fetch_checkpoint.py can download them one by one with retries (robust on flaky connections)."""
    import hashlib
    import json
    import shutil

    src = Path(VOL) / ckpt
    dst = Path(RUNS) / "download"
    shutil.rmtree(dst, ignore_errors=True)
    manifest = {"ckpt": ckpt, "files": []}
    for f in sorted(src.rglob("*")):
        if not f.is_file():
            continue
        rel = str(f.relative_to(src))
        h, parts = hashlib.sha256(), []
        with open(f, "rb") as fh:
            i = 0
            while chunk := fh.read(part_mb * 2**20):
                h.update(chunk)
                part = dst / f"{rel}.part{i:03d}"
                part.parent.mkdir(parents=True, exist_ok=True)
                part.write_bytes(chunk)
                parts.append({"name": str(part.relative_to(VOL)), "size": len(chunk),
                              "sha256": hashlib.sha256(chunk).hexdigest()})
                i += 1
        manifest["files"].append({"path": rel, "size": f.stat().st_size, "sha256": h.hexdigest(), "parts": parts})
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=1))
    volume.commit()
    print(f"{len(manifest['files'])} files split into {sum(len(x['parts']) for x in manifest['files'])} parts")
    return manifest
