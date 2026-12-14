"""Download a checkpoint from the Modal volume in verified chunks (for slow / flaky connections).

    modal run modal_app.py::split_for_download --ckpt runs/smolvla_tx60/checkpoints/015000/pretrained_model
    python fetch_checkpoint.py ~/smolvla_tx60_runs/modal/pretrained_model

Each part (default 50 MB) is fetched with `modal volume get`, checked against its SHA-256 and retried
until it matches; files whose full SHA-256 already matches locally are skipped, so the script can be
re-run after an interruption.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VOLUME = "smolvla-tx60"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(2**24):
            h.update(chunk)
    return h.hexdigest()


def get(remote: str, local: Path, retries: int) -> None:
    for attempt in range(1, retries + 1):
        local.unlink(missing_ok=True)
        r = subprocess.run(["modal", "volume", "get", "--force", VOLUME, remote, str(local)],
                           capture_output=True, text=True)
        if local.exists():
            return
        err = (r.stderr.strip().splitlines() or ["?"])[-1][:100]
        print(f"    retry {attempt}: {err}", flush=True)
        time.sleep(min(60, 5 * attempt))
    raise SystemExit(f"giving up on {remote}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="local pretrained_model directory")
    ap.add_argument("--retries", type=int, default=20)
    a = ap.parse_args()
    out = Path(a.out).expanduser()
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp())
    get("runs/download/manifest.json", tmp / "manifest.json", a.retries)
    manifest = json.loads((tmp / "manifest.json").read_text())
    for f in manifest["files"]:
        target = out / f["path"]
        if target.exists() and target.stat().st_size == f["size"] and sha256(target) == f["sha256"]:
            print(f"ok (cached) {f['path']}")
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target.with_suffix(target.suffix + ".partial"), "wb") as w:
            for i, p in enumerate(f["parts"]):
                part = tmp / "part"
                for attempt in range(1, a.retries + 1):
                    get(p["name"], part, a.retries)
                    if part.stat().st_size == p["size"] and sha256(part) == p["sha256"]:
                        break
                    print(f"    part {i} checksum mismatch, retry {attempt}", flush=True)
                else:
                    raise SystemExit(f"part {p['name']} never matched its checksum")
                w.write(part.read_bytes())
                print(f"  {f['path']}: part {i + 1}/{len(f['parts'])}", flush=True)
        target.with_suffix(target.suffix + ".partial").replace(target)
        if sha256(target) != f["sha256"]:
            raise SystemExit(f"{f['path']}: final checksum mismatch")
        print(f"ok {f['path']} ({f['size'] / 2**20:.1f} MB, sha256 verified)", flush=True)
    print(f"checkpoint complete in {out}")


if __name__ == "__main__":
    sys.exit(main())
