"""Run squaring.py for many seeds in parallel, then make contact sheets to browse.

  uv run python batch.py 1-100                    # seeds 1..100 into out/batch/
  uv run python batch.py 1-100 --grid 1600 --outdir out/big -- --smooth 0.04
  uv run python batch.py 5,17,42 -- --method greedy

Anything after "--" is passed through to squaring.py. For each seed this writes
seed<N>_{square,circle,both}.png and seed<N>.log; then sheet<i>.png (12 seeds
per sheet) and summary.tsv (dust, piece areas), both sorted least dusty first. Seeds whose outputs already
exist are skipped, so you can extend a range or rerun after an interruption.
To re-render a favourite bigger, or animate it:

  uv run python squaring.py --grid 3000 --from-log out/batch/seed42.log --animate out/seed42.mp4
"""

import argparse
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from contact_sheet import make_sheet


def parse_seeds(spec):
    seeds = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            seeds += range(int(a), int(b) + 1)
        else:
            seeds.append(int(part))
    return seeds


def main():
    argv = sys.argv[1:]
    passthrough = []
    if "--" in argv:
        i = argv.index("--")
        argv, passthrough = argv[:i], argv[i + 1 :]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("seeds", help="e.g. 1-100 or 3,7,20-30")
    ap.add_argument("--grid", type=int, default=1200, help="grid for every run (default: 1200)")
    ap.add_argument("--outdir", default="out/batch", help="output folder (default: out/batch)")
    ap.add_argument("--jobs", type=int, default=None, help="parallel runs (default: cores / 4)")
    ap.add_argument("--per-sheet", type=int, default=12, help="seeds per contact sheet (default: 12)")
    args = ap.parse_args(argv)

    seeds = parse_seeds(args.seeds)
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    cores = os.cpu_count() or 4
    jobs = args.jobs or max(1, cores // 4)
    env = dict(os.environ, NUMBA_NUM_THREADS=str(max(1, cores // jobs)))
    here = Path(__file__).resolve().parent

    def run(seed):
        if (out / f"seed{seed}_both.png").exists():
            return seed, "skipped (exists)"
        cmd = [sys.executable, str(here / "squaring.py"), "--grid", str(args.grid), "--seed", str(seed),
               "--outdir", str(out), "--prefix", f"seed{seed}_", *passthrough]
        with open(out / f"seed{seed}.log", "w") as log:
            r = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=log, env=env)
        return seed, "ok" if r.returncode == 0 else f"FAILED (see seed{seed}.log)"

    t0 = time.time()
    print(f"{len(seeds)} seeds, {jobs} at a time, grid {args.grid}, into {out}/", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        futs = [ex.submit(run, s) for s in seeds]
        for i, f in enumerate(as_completed(futs), 1):
            seed, status = f.result()
            print(f"  [{i}/{len(seeds)}] seed {seed}: {status}  ({time.time() - t0:.0f}s)", flush=True)

    # Summary of everything in the directory (including earlier batches).
    rows = []
    for logf in sorted(out.glob("seed*.log"), key=lambda p: int(re.search(r"\d+", p.name).group())):
        text = logf.read_text()
        m = re.search(r"dust[^\d]*([\d.]+), piece areas ([\d. ]+)", text)
        if m and (out / f"{logf.stem}_both.png").exists():
            rows.append((int(re.search(r"\d+", logf.name).group()), float(m.group(1)), m.group(2).strip()))
    rows.sort(key=lambda r: (r[1], r[0]))  # least dusty first
    with open(out / "summary.tsv", "w") as f:
        f.write("seed\tdust\tpiece_areas\n")
        for r in rows:
            f.write(f"{r[0]}\t{r[1]:.3f}\t{r[2]}\n")

    for old in out.glob("sheet*.png"):
        old.unlink()
    sheets = []
    for i in range(0, len(rows), args.per_sheet):
        chunk = rows[i : i + args.per_sheet]
        files = [out / f"seed{r[0]}_both.png" for r in chunk]
        labels = [f"seed {r[0]}  (dust {r[1]:.3f})" for r in chunk]
        sheets.append(make_sheet(files, out / f"sheet{i // args.per_sheet + 1}.png", labels=labels))
    print(f"wrote {out}/summary.tsv and {len(sheets)} contact sheet(s): " + ", ".join(p.name for p in sheets))


if __name__ == "__main__":
    main()
