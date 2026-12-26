#!/usr/bin/env python3
"""infr against llama.cpp on Metal, one cell at a time, llama.cpp first and last (L, I, I, L).

    scripts/metal-baseline.py --infr target/release/infr --llama-bench PATH --out runs.jsonl \
        MODEL.gguf pp512@d0 tg128@d0 pp512@d16k tg256@d16k
    scripts/metal-baseline.py --test

`infr compare --standard` runs I, L, L, I, counts each run's first repetition and reads the load
from /proc, which macOS does not have. Here every process runs one repetition more than counted and
the first is dropped for both tools; a cell counts only if the two rounds of each tool agree within
3%, and is otherwise repeated once, whole, at the end. A cell waits at most 3 minutes for a 1-minute
load of 3 or less and is then skipped. Every repetition goes to the --out file, one JSON line per
process, before anything is judged.
"""
import argparse, datetime, json, os, re, subprocess, sys, time

COUNTED, AGREE, GAP_SECS, LOAD_MAX, LOAD_WAIT_SECS = 3, 0.03, 5, 3.0, 180
ORDER = "LIIL"


def parse_cell(name):
    m = re.fullmatch(r"(pp|tg)(\d+)(k?)@d(\d+)(k?)", name)
    if not m:
        raise ValueError(f"not a cell: {name}")
    n = int(m[2]) * (1024 if m[3] else 1)
    return (n, 0, int(m[4]) * (1024 if m[5] else 1)) if m[1] == "pp" else (0, n, int(m[4]) * (1024 if m[5] else 1))


def samples(tool, text):
    """The t/s of every repetition in the tool's JSON; exactly one row is expected."""
    rows = json.loads(text)
    if len(rows) != 1:
        raise ValueError(f"{len(rows)} rows, expected 1")
    reps = rows[0]["samples_ts" if tool == "L" else "reps_ts"]
    if len(reps) != COUNTED + 1 or min(reps) <= 0:
        raise ValueError(f"unexpected repetitions: {reps}")
    return reps


def judge(rounds):
    """`rounds` is [(tool, reps)] in ORDER. Returns the means, the ratio and the worst disagreement."""
    mean = lambda v: sum(v) / len(v)
    per = {t: [mean(r[1:]) for u, r in rounds if u == t] for t in "LI"}
    gap = {t: abs(a - b) / max(a, b) for t, (a, b) in per.items()}
    out = {t: mean(v) for t, v in per.items()}
    return {"infr": out["I"], "llama": out["L"], "ratio": out["I"] / out["L"], "gap": gap, "ok": max(gap.values()) <= AGREE}


def therm():
    r = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if l.strip()]


def wait_for_load():
    end = time.time() + LOAD_WAIT_SECS
    while os.getloadavg()[0] > LOAD_MAX:
        if time.time() > end:
            return False
        time.sleep(5)
    return True


def run_cell(a, model, name, attempt, out):
    if not wait_for_load():
        print(f"{name}: skipped, load {os.getloadavg()[0]:.2f} for {LOAD_WAIT_SECS} s", flush=True)
        return None
    p, n, d = parse_cell(name)
    shape = ["-p", str(p), "-n", str(n), "-d", str(d), "-r", str(COUNTED + 1)]
    cmd = {"L": [a.llama_bench, "-m", model, "-dev", "MTL0", "-ngl", "99", "-fa", "auto", *shape, "-o", "json"],
           "I": [a.infr, "bench", model, "--dev", "metal", *shape, "--json"]}
    rounds = []
    for i, tool in enumerate(ORDER):
        if i:
            time.sleep(GAP_SECS)
        start, load, before, t = datetime.datetime.now().astimezone().isoformat("T", "seconds"), os.getloadavg()[0], therm(), time.time()
        r = subprocess.run(cmd[tool], capture_output=True, text=True, stdin=subprocess.DEVNULL)
        rec = {"model": os.path.basename(model), "cell": name, "attempt": attempt, "tool": tool, "round": i, "start": start,
               "secs": round(time.time() - t, 1), "load": load, "therm": [before, therm()], "cmd": cmd[tool], "rc": r.returncode,
               "stdout": r.stdout, "stderr": r.stderr[-2000:]}
        out.write(json.dumps(rec) + "\n"), out.flush()
        if r.returncode:
            print(f"{name}: {tool} failed, exit {r.returncode}: {r.stderr.strip()[-200:]}", flush=True)
            return None
        rounds.append((tool, samples(tool, r.stdout)))
    j = judge(rounds)
    print(f"{name}: infr {j['infr']:.1f}  llama.cpp {j['llama']:.1f}  ratio {j['ratio']:.3f}  rounds differ by "
          f"I {j['gap']['I']:.1%}, L {j['gap']['L']:.1%}  {'ok' if j['ok'] else 'NOT STEADY'}", flush=True)
    return j


def self_test():
    assert parse_cell("pp512@d16k") == (512, 0, 16384) and parse_cell("tg128@d0") == (0, 128, 0) and parse_cell("pp4@d4k") == (4, 0, 4096)
    flat = lambda v: [1.0, v, v, v]  # the dropped first repetition must not count
    good = judge([("L", flat(100)), ("I", flat(50)), ("I", flat(51)), ("L", flat(102))])
    assert good["ok"] and abs(good["ratio"] - 0.5) < 1e-9, good
    for bad in ([("L", flat(100)), ("I", flat(50)), ("I", flat(50)), ("L", flat(104))], [("L", flat(100)), ("I", flat(50)), ("I", flat(53)), ("L", flat(100))]):
        assert not judge(bad)["ok"], bad
    for text in ("[]", '[{"reps_ts": [1, 2, 3]}]', '[{"reps_ts": [1, 2, 3, 0]}]'):
        try:
            samples("I", text)
        except ValueError:
            continue
        raise AssertionError(f"accepted {text}")
    print("self-test passed")


def main():
    if sys.argv[1:] == ["--test"]:
        return self_test()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in ("--infr", "--llama-bench", "--out"):
        ap.add_argument(f, required=True)
    ap.add_argument("model"), ap.add_argument("cells", nargs="+")
    a = ap.parse_args()
    for c in a.cells:
        parse_cell(c)
    with open(a.out, "a") as out:
        unsteady = [c for c in a.cells if (j := run_cell(a, a.model, c, 1, out)) and not j["ok"]]
        for c in unsteady:
            print(f"repeating {c}", flush=True)
            run_cell(a, a.model, c, 2, out)


if __name__ == "__main__":
    main()
