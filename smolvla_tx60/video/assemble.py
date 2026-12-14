"""Join the rendered segments into the final demo video with fades and background music.

    python assemble.py            # -> ../outputs/smolvla_tx60_demo.mp4
"""
import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILD = HERE / "build"
ORDER = ["cover", "robot", "cell", "vla", "demos", "training", "inference", "results",
         "robust_chart", "robust_ok", "robust_fail", "closing"]
OUT = HERE.parent / "outputs" / "smolvla_tx60_demo.mp4"
FADE = 0.4


def dur(p: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "json", str(p)],
                       capture_output=True, text=True, check=True)
    return float(json.loads(r.stdout)["format"]["duration"])


def main():
    missing = [s for s in ORDER if not (BUILD / f"{s}.mp4").exists()]
    if missing:
        sys.exit(f"missing segments: {missing}")
    faded = []
    for s in ORDER:
        src, dst = BUILD / f"{s}.mp4", BUILD / "faded" / f"{s}.mp4"
        dst.parent.mkdir(exist_ok=True)
        d = dur(src)
        vf = f"fade=t=in:st=0:d={FADE},fade=t=out:st={d - FADE:.3f}:d={FADE}"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", vf, "-c:v", "libx264", "-crf", "18",
                        "-preset", "medium", "-pix_fmt", "yuv420p", "-r", "30", str(dst)], check=True)
        faded.append(dst)
        print(f"{s:13s} {d:5.1f} s")
    lst = BUILD / "concat.txt"
    lst.write_text("".join(f"file '{p.as_posix()}'\n" for p in faded))
    silent = BUILD / "video_silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    str(silent)], check=True)
    total = dur(silent)
    music = BUILD / "music.wav"
    subprocess.run([sys.executable, str(HERE / "music.py"), f"{total + 1:.1f}", str(music)], check=True)
    af = f"volume=0.55,afade=t=out:st={total - 3.5:.2f}:d=3.5"
    OUT.parent.mkdir(exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(silent), "-i", str(music), "-map", "0:v", "-map", "1:a",
                    "-c:v", "copy", "-af", af, "-c:a", "aac", "-b:a", "192k", "-shortest", "-movflags", "+faststart",
                    str(OUT)], check=True)
    print(f"wrote {OUT}  ({total:.1f} s, {OUT.stat().st_size / 2**20:.1f} MB)")


if __name__ == "__main__":
    main()
