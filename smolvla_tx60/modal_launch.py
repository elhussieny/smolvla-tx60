"""Start / check training as a *deployed* Modal function, so the job does not depend on this laptop.

`modal run --detach` keeps an ephemeral app alive only while the local client is healthy; on this
machine the app stopped twice when the client died (expired token, then a network change). A function
of a deployed app started with .spawn() runs on Modal until it finishes, whatever happens locally.

    modal deploy modal_app.py                                        # once, and after editing modal_app.py
    python modal_launch.py --dataset tx60_multi --updates 20000      # start; prints a call id
    python modal_launch.py --dataset tx60_multi --updates 20000 --resume
    python modal_launch.py --dataset tx60_multi --updates 20000 --fresh   # delete the old run first
    python modal_launch.py --dataset tx60_multi --updates 20000 --unfreeze --fresh  # train VLM too
    python modal_launch.py --status <call_id>                        # running / finished / failed
    python modal_launch.py --cancel <call_id>
train() resumes automatically whenever the run already has a checkpoint (also after a Modal retry).
Logs:  modal app logs smolvla-tx60     or the Modal dashboard.
The dataset must already be on the volume (it is uploaded by `modal run modal_app.py --dataset ...`
or `modal volume put`).
"""
import argparse

import modal

APP = "smolvla-tx60"

ap = argparse.ArgumentParser()
ap.add_argument("--dataset", default="tx60_pick_place")
ap.add_argument("--updates", type=int, default=15000)
ap.add_argument("--resume", action="store_true")
ap.add_argument("--gpu", default=None, help="override the GPU type (default: as in modal_app.py)")
ap.add_argument("--status", default=None, help="call id to check")
ap.add_argument("--cancel", default=None, help="call id to cancel")
ap.add_argument("--unfreeze", action="store_true", help="also fine-tune the vision encoder and the VLM")
ap.add_argument("--fresh", action="store_true", help="delete the run's checkpoints before starting")
a = ap.parse_args()

if a.cancel:
    modal.FunctionCall.from_id(a.cancel).cancel()
    print("cancelled", a.cancel)
elif a.status:
    call = modal.FunctionCall.from_id(a.status)
    try:
        print("finished:", call.get(timeout=0))
    except TimeoutError:
        print("still running")
else:
    if a.fresh:
        print("cleared", modal.Function.from_name(APP, "clear_run").remote(dataset=a.dataset, unfreeze=a.unfreeze))
    f = modal.Function.from_name(APP, "train")
    if a.gpu:
        f = f.with_options(gpu=a.gpu)
    call = f.spawn(updates=a.updates, resume=a.resume, dataset=a.dataset, unfreeze=a.unfreeze)
    print(f"started training on Modal: dataset {a.dataset}, {a.updates} updates, resume={a.resume}, "
          f"unfreeze={a.unfreeze}")
    print(f"call id: {call.object_id}   (check: python modal_launch.py --status {call.object_id})")
