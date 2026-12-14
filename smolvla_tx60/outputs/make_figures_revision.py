"""Figures and numbers for the revised manuscript (results in ../outputs/revision, from ../modal_eval.py).

    cd smolvla_tx60/paper_discover && python make_figures_revision.py

deploy.pdf     success versus observation delay (asynchronous execution) and episode times per CPU
heldout.pdf    training-set and held-out loss / open-loop action error of the three-object runs
prints         every number used in the revised text and tables (also written to revision_numbers.txt)
"""
import json
import math
from collections import Counter
from math import comb, sqrt
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REV = ROOT / "outputs" / "revision"
FIG = HERE / "figures"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
INK, MUTED, GRID = "#1f1f1e", "#5f5f5c", "#d9d9d6"
BLUE, ORANGE, GREY = "#2f6aa3", "#d7862b", "#7a7a76"
DT = 0.05
LINES = []


def say(*a):
    s = " ".join(str(x) for x in a)
    print(s)
    LINES.append(s)


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h), min(1, c + h)


def mcnemar(a, b):
    """exact two-sided McNemar p for paired booleans"""
    n01 = sum(x and not y for x, y in zip(a, b))
    n10 = sum(y and not x for x, y in zip(a, b))
    n = n01 + n10
    if n == 0:
        return 1.0, n01, n10
    k = min(n01, n10)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)
    return p, n01, n10


def load(name):
    p = REV / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def eps(name):
    r = load(name)
    return r["episodes"] if r else None


def category(e, radius=0.04):
    if e["success"]:
        return "success"
    t = e["target"]
    if any(i != t for i in e["lifted"]):
        return "wrong_lifted"
    if e["approached"] is None:
        return "no_attempt"
    if e["approach_dist_m"] > radius:
        return "between"
    if e["approached"] != t:
        return "wrong_closed"
    if t not in e["lifted"]:
        return "missed_target"
    return "target_not_placed"


CATS = ["success", "wrong_lifted", "wrong_closed", "between", "missed_target", "target_not_placed", "no_attempt"]


# ---------------------------------------------------------------------------------------------- timing
def timing():
    say("== latency per CPU (s per 50-action chunk)")
    old = {"single": json.loads((ROOT / "outputs/eval_modal15k/eval_episodes.json").read_text()),
           "multi": json.loads((ROOT / "outputs/eval_multi/episodes.json").read_text())}
    for k, E in old.items():
        ms = np.concatenate([e["chunk_ms"] for e in E]) / 1e3
        say(f"M3 Pro 5 thr {k}: mean {ms.mean():.2f} p95 {np.percentile(ms, 95):.2f} max {ms.max():.2f} "
            f"-> d mean {math.ceil(ms.mean() / DT)} p95 {math.ceil(np.percentile(ms, 95) / DT)}")
        t = np.array([e["time_s"] for e in E])
        inf = np.array([sum(e["chunk_ms"]) / 1e3 for e in E])
        s = np.array([e["success"] for e in E])
        nq = np.array([len(e["chunk_ms"]) for e in E])
        say(f"   successes: sim {t[s].mean():.2f} s, sync robot time {(t + inf)[s].mean():.2f} s "
            f"(range {(t + inf)[s].min():.2f}-{(t + inf)[s].max():.2f}), {nq[s].mean():.1f} queries")
    lat = json.loads((REV / "latency_x86.json").read_text())
    for r in lat:
        say(f"x86 {r['threads']} cores: single {r['single']['mean']:.2f} (p95 {r['single']['p95']:.2f}), "
            f"multi {r['multi']['mean']:.2f} (p95 {r['multi']['p95']:.2f}); env step+render {r['single']['env_step_ms']:.0f} ms")
    for name in ["single__measured__compensated__he25__c4_v2", "single__measured__compensated__he25__c8_v2",
                 "frozen300__measured__compensated__he25__c4_v2", "frozen300__measured__compensated__he25__c8_v2",
                 "single__fixed0__compensated__he25__c4", "frozen300__fixed0__compensated__he25__c4"]:
        E = eps(name)
        if not E:
            continue
        inf = np.concatenate([e["inference_s"] for e in E])
        s = np.array([e["success"] for e in E])
        sim = np.array([e["sim_time_s"] for e in E])
        sync = np.array([e["sync_robot_time_s"] for e in E])
        stall = np.array([e["stall_steps"] for e in E]) * DT
        d = np.concatenate([e["delay_steps"] for e in E])
        say(f"{name}: {s.sum()}/{len(E)} {100 * s.mean():.0f}% CI {tuple(round(100 * x) for x in wilson(s.sum(), len(E)))}, "
            f"inf mean {inf.mean():.2f} p95 {np.percentile(inf, 95):.2f}, d median {np.median(d):.0f}, "
            f"succ sim/robot time {sim[s].mean() if s.any() else float('nan'):.2f} s, stall {stall[s].mean() if s.any() else float('nan'):.2f} s, "
            f"sync robot time (succ) {sync[s].mean() if s.any() else float('nan'):.2f}")


# ---------------------------------------------------------------------------------------------- delay sweep
def sweep():
    say("== success vs delay (compensated); naive at 20")
    out = {}
    for run, n in (("single", 50), ("frozen300", 60)):
        rows = []
        for d in (0, 5, 10, 15, 20, 25, 30, 40):
            nm = f"{run}__fixed{d}__compensated__he25__c4" + ("_v2" if d >= 30 else "")
            E = eps(nm)
            if not E:
                continue
            s = np.array([e["success"] for e in E])
            sim = np.array([e["sim_time_s"] for e in E])
            st = np.array([e["stall_steps"] for e in E]) * DT
            rows.append((d, s.sum(), len(E), sim[s].mean() if s.any() else np.nan, st[s].mean() if s.any() else np.nan))
            extra = ""
            if run == "frozen300":
                c = Counter(category(e) for e in E)
                extra = f" wrong_in_bin {sum(e['wrong_object'] for e in E)} cats {dict(c)}"
            say(f"{run} d={d:2d} ({d * DT:.2f} s): {s.sum()}/{len(E)}, succ time {rows[-1][3]:.2f} s, stall {rows[-1][4]:.2f} s{extra}")
        E = eps(f"{run}__fixed20__naive__he25__c4")
        nv = (sum(e["success"] for e in E), len(E)) if E else None
        say(f"{run} naive d=20: {nv}")
        out[run] = (rows, nv)
    return out


def fig_deploy(sw):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), constrained_layout=True)
    ax = axes[0]
    for run, col, lab in (("single", BLUE, "single object"), ("frozen300", ORANGE, "three objects (frozen, 300)")):
        rows, nv = sw[run]
        d = np.array([r[0] for r in rows]) * DT
        p = np.array([r[1] / r[2] for r in rows]) * 100
        ci = np.array([wilson(r[1], r[2]) for r in rows]) * 100
        ax.fill_between(d, ci[:, 0], ci[:, 1], color=col, alpha=0.15, lw=0)
        ax.plot(d, p, "-o", color=col, ms=3, lw=1.2, label=f"{lab}, time-aligned")
        if nv:
            ax.plot([20 * DT + (0.04 if run == "single" else -0.04)], [100 * nv[0] / nv[1]], "x", color=col, ms=6, mew=1.5,
                    label=f"{lab}, naive switch")
    ax.axvspan(0.93, 1.18, color=GRID, alpha=0.7, lw=0)
    ax.text(1.055, 104, "M3 Pro", ha="center", va="bottom", fontsize=6.5, color=MUTED)
    ax.axvline(1.25, color=INK, lw=0.6, ls="--")
    ax.text(1.27, 55, "$t_{\\mathrm{inf}} = H_e\\Delta t$", fontsize=6.5, color=INK, rotation=90, va="center")
    ax.set_xlabel("observation delay $d\\,\\Delta t$ [s]")
    ax.set_ylabel("success [%]")
    ax.set_ylim(-3, 112)
    ax.set_xlim(-0.05, 2.1)
    ax.grid(axis="y", color=GRID, lw=0.5)
    ax.legend(fontsize=6, frameon=False, loc="lower left")
    ax.set_title("(a) asynchronous execution with a stale observation", fontsize=8, loc="left")

    ax = axes[1]
    # robot time per successful single-object episode
    bars = []
    E = json.loads((ROOT / "outputs/eval_modal15k/eval_episodes.json").read_text())
    t = np.array([e["time_s"] for e in E]); inf = np.array([sum(e["chunk_ms"]) / 1e3 for e in E])
    bars.append(("M3 Pro\nsync", (t + inf).mean(), inf.mean(), 50, 50))
    E = eps("single__fixed20__compensated__he25__c4")
    s = np.array([e["success"] for e in E]); sim = np.array([e["sim_time_s"] for e in E])
    bars.append(("M3 Pro\nasync$^*$", sim[s].mean(), 20 * DT, s.sum(), len(E)))
    for c in (8, 4):
        Es = eps(f"single__measured__compensated__he25__c{c}_v2")
        if Es:
            s = np.array([e["success"] for e in Es]); sim = np.array([e["sim_time_s"] for e in Es])
            st = np.array([e["stall_steps"] for e in Es]) * DT
            sy = np.array([e["sync_robot_time_s"] - e["sim_time_s"] for e in Es])
            bars.append((f"x86 {c}c\nasync", sim[s].mean() if s.any() else np.nan, st[s].mean() if s.any() else np.nan,
                         s.sum(), len(Es)))
    x = np.arange(len(bars))
    tot = np.array([b[1] for b in bars]); idle = np.array([b[2] for b in bars])
    ax.bar(x, tot - idle, color=BLUE, width=0.6, label="arm moving")
    ax.bar(x, idle, bottom=tot - idle, color=GRID, edgecolor=MUTED, lw=0.4, width=0.6, label="arm waiting for inference")
    ax.axhline(6.85, color=INK, lw=0.6, ls=":")
    ax.text(len(bars) - 0.5, 6.95, "scripted expert", fontsize=6, ha="right", va="bottom")
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.3, f"{b[1]:.1f} s\n{b[3]}/{b[4]}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x, [b[0] for b in bars], fontsize=6.5)
    ax.set_ylabel("episode time, successes [s]")
    ax.set_ylim(0, max(tot) * 1.3)
    ax.legend(fontsize=6, frameon=False, loc="upper left")
    ax.set_title("(b) single-object episode time on the robot", fontsize=8, loc="left")
    fig.savefig(FIG / "deploy.pdf")
    fig.savefig(FIG / "deploy.png", dpi=200)


# ---------------------------------------------------------------------------------------------- grounding
def grounding():
    say("== three-object outcome categories (sync, x86, radius 40 mm)")
    orig = {"frozen300": "eval_multi", "frozen900": "eval_multi900", "unfrozen300": "eval_multi_unfrozen"}
    res = {}
    for run in ("frozen300", "frozen900", "unfrozen300"):
        reps = []
        for rep in (0, 1, 2):
            nm = f"{run}__fixed0__compensated__he25__c4" + (f"__rep{rep}" if rep else "")
            E = eps(nm)
            if E:
                reps.append(E)
        if not reps:
            continue
        old = json.loads((ROOT / "outputs" / orig[run] / "episodes.json").read_text())
        say(f"{run}: original success {sum(e['success'] for e in old)}/60, wrong-in-bin {sum(e['wrong_object'] for e in old)}")
        for i, E in enumerate(reps):
            c = Counter(category(e) for e in E)
            p, a, b = mcnemar([e["success"] for e in old], [e["success"] for e in E])
            say(f"  rep{i}: success {c['success']}/60, wrong-in-bin {sum(e['wrong_object'] for e in E)}, "
                + ", ".join(f"{k} {c[k]}" for k in CATS[1:]) + f"  | vs original McNemar p={p:.2f} ({a} vs {b})")
        tot = Counter()
        for E in reps:
            tot.update(category(e) for e in E)
        n = 60 * len(reps)
        res[run] = (tot, n, sum(sum(e["wrong_object"] for e in E) for E in reps))
        say(f"  pooled over {len(reps)} evaluations (n={n}): " + ", ".join(f"{k} {tot[k]} ({100 * tot[k] / n:.0f}%)" for k in CATS)
            + f", wrong-in-bin {res[run][2]}")
        # per object
        for o, name in enumerate(("cube", "cylinder", "hex")):
            co = Counter(category(e) for E in reps for e in E if e["target"] == o)
            say(f"    {name}: " + ", ".join(f"{k} {co[k]}" for k in CATS))
        # selection when the target is approached precisely: closing positions
        dist = [e["approach_dist_m"] * 1e3 for E in reps for e in E if e["approach_dist_m"] is not None]
        say(f"  closing distance to nearest object: median {np.median(dist):.0f} mm")
    # paired comparison pooled: frozen300 vs others per evaluation rep
    for other in ("frozen900", "unfrozen300"):
        a = [e["success"] for rep in (0, 1, 2) for e in (eps(f"frozen300__fixed0__compensated__he25__c4" + (f"__rep{rep}" if rep else "")) or [])]
        b = [e["success"] for rep in (0, 1, 2) for e in (eps(f"{other}__fixed0__compensated__he25__c4" + (f"__rep{rep}" if rep else "")) or [])]
        if len(a) == len(b) and a:
            p, x, y = mcnemar(a, b)
            say(f"  frozen300 vs {other} pooled paired: p={p:.4f} ({x} only frozen300, {y} only {other})")
    return res


def fig_outcomes():
    runs = [("frozen300", "frozen, 300"), ("frozen900", "frozen, 900"), ("unfrozen300", "unfrozen, 300")]
    cats = [("success", "success", "#2f6aa3"), ("wrong_lifted", "wrong object lifted", "#b2432f"),
            ("wrong_closed", "closed on wrong object", "#e39a86"), ("between", "closed between objects", "#d7862b"),
            ("missed_target", "missed grasp (target)", "#bdbdb8"), ("target_not_placed", "target not placed", "#7a7a76")]
    objs = ["cube", "cylinder", "hex. prism"]
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True, constrained_layout=True)
    for ax, (run, lab) in zip(axes, runs):
        E = [e for rep in (0, 1, 2) for e in (eps(f"{run}__fixed0__compensated__he25__c4" + (f"__rep{rep}" if rep else "")) or [])]
        bottom = np.zeros(3)
        for key, name, col in cats:
            v = np.array([sum(category(e) == key for e in E if e["target"] == o) for o in range(3)])
            ax.bar(range(3), v, bottom=bottom, color=col, width=0.65, label=name, edgecolor="white", lw=0.3)
            for i in range(3):
                if v[i] >= 5:
                    ax.text(i, bottom[i] + v[i] / 2, str(v[i]), ha="center", va="center", fontsize=6,
                            color="white" if key in ("success", "wrong_lifted") else INK)
            bottom += v
        ax.set_xticks(range(3), objs, fontsize=6.5)
        ax.set_title(lab + " demos", fontsize=8)
        ax.set_ylim(0, 60)
    axes[0].set_ylabel("episodes (of 60)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="outside right center", fontsize=6, frameon=False)
    fig.savefig(FIG / "outcomes.pdf")
    fig.savefig(FIG / "outcomes.png", dpi=200)


# ---------------------------------------------------------------------------------------------- held-out
def heldout():
    p = REV / "heldout_loss.json"
    if not p.exists():
        say("no heldout_loss.json yet")
        return
    R = json.loads(p.read_text())
    say("== held-out vs training-set loss")
    frames = {"single": 27400, "frozen300": 41061, "unfrozen300": 41061, "frozen900": 123386}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), constrained_layout=True)
    for run, col, lab in (("frozen300", BLUE, "frozen, 300 demos"), ("frozen900", ORANGE, "frozen, 900 demos"),
                          ("unfrozen300", GREY, "unfrozen, 300 demos"), ("single", "#3c8d5a", "single object")):
        for ds_kind, ls in (("train", ":"), ("heldout", "-")):
            rr = sorted([r for r in R if r["run"] == run and (("heldout" in r["dataset"]) == (ds_kind == "heldout"))],
                        key=lambda r: r["step"])
            if not rr:
                continue
            ep = np.array([r["step"] * 32 / frames[run] for r in rr])
            for ax, key in zip(axes, ("loss", "joint_err_deg")):
                if run == "single":
                    continue
                ax.plot(ep, [r[key] for r in rr], ls, color=col, lw=1.2, marker="o" if ds_kind == "heldout" else None,
                        ms=2.5, label=f"{lab}, {'held-out' if ds_kind == 'heldout' else 'training set'}")
            for r in rr:
                say(f"{run:12s} {ds_kind:8s} step {r['step']:6d} ep {r['step'] * 32 / frames[run]:5.1f}: loss {r['loss']:.4f} "
                    f"(sem {r['loss_sem']:.4f}) joint {r['joint_err_deg']:.3f} deg grip {r['gripper_err_mm']:.2f} mm")
    axes[0].set_ylabel("flow-matching loss")
    axes[1].set_ylabel("open-loop joint error [deg]")
    for ax, t in zip(axes, ("(a) loss", "(b) action error, first 25 actions")):
        ax.set_xlabel("passes over the training data")
        ax.grid(color=GRID, lw=0.5)
        ax.set_title(t, fontsize=8, loc="left")
    axes[0].legend(fontsize=5.5, frameon=False, ncol=1)
    fig.savefig(FIG / "heldout.pdf")
    fig.savefig(FIG / "heldout.png", dpi=200)


if __name__ == "__main__":
    timing()
    sw = sweep()
    fig_deploy(sw)
    grounding()
    fig_outcomes()
    heldout()
    (HERE / "revision_numbers.txt").write_text("\n".join(LINES) + "\n")
