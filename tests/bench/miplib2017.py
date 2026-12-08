#!/usr/bin/env python3
"""MIPLIB 2017 benchmark driver: GoST (CLI) against HiGHS on the same instances.

Each instance is solved by both solvers with the same time limit, in
separate processes (a crash or a memory blow-up of one instance does not
stop the run), one thread each. Results are appended to a CSV as they come,
so the run can be stopped and resumed: instances already in the CSV are
skipped.

Usage (from the repository root):
    go build -o /tmp/gost ./cmd/gost
    python3 tests/bench/miplib2017.py DIR [--limit 60] [--out results.csv]
        [--solu miplib2017-v31.solu] [--only name1,name2] [--jobs 2]

DIR holds the instances (*.mps.gz) of benchmark.zip. With --solu (the
MIPLIB optimal values file), each answer is also checked: a solver whose
objective beats the known optimum, or whose bound cuts it off, is flagged
WRONG (the most important column: speed means nothing if answers are wrong).
"""
import argparse, csv, glob, math, os, re, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

MEM_LIMIT_KB = 3 * 1024 * 1024  # per process (7 GB machine, 2 processes)


def run_gost(path, limit):
    t0 = time.time()
    cmd = f"ulimit -v {MEM_LIMIT_KB}; exec /tmp/gost -q -time {limit}s {path}"
    try:
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, timeout=limit * 2 + 120)
        out = p.stdout + p.stderr
    except subprocess.TimeoutExpired:
        return dict(status="killed", obj="", bound="", nodes="", time=round(time.time() - t0, 1))
    m = re.search(r"status=(\S+(?: limit| trouble)?) obj=(\S+) bound=(\S+) nodes=(\d+) time=([\d.]+)s", out)
    if not m:
        err = "crash" if p.returncode else "noresult"
        if "out of memory" in out or "cannot allocate" in out:
            err = "memory"
        return dict(status=err, obj="", bound="", nodes="", time=round(time.time() - t0, 1))
    # wall time, reading included, as for HiGHS
    return dict(status=m.group(1).replace(" ", "_"), obj=m.group(2), bound=m.group(3), nodes=m.group(4), time=round(time.time() - t0, 2))


HIGHS_CODE = r"""
import highspy, sys, time
h = highspy.Highs()
h.setOptionValue('output_flag', False)
h.setOptionValue('time_limit', float(sys.argv[2]))
h.setOptionValue('threads', 1)
h.setOptionValue('mip_rel_gap', 1e-4)
t0 = time.time()
h.readModel(sys.argv[1])
h.run()
info = h.getInfo()
st = h.modelStatusToString(h.getModelStatus()).lower().replace(' ', '_')
print(f"RESULT {st} {info.objective_function_value} {info.mip_dual_bound} {info.mip_node_count} {time.time()-t0:.2f}")
"""


def run_highs(path, limit):
    t0 = time.time()
    try:
        p = subprocess.run(["bash", "-c", f"ulimit -v {MEM_LIMIT_KB}; exec python3 -c \"$0\" \"$1\" {limit}", HIGHS_CODE, path],
                           capture_output=True, text=True, timeout=limit * 2 + 120)
        out = p.stdout
    except subprocess.TimeoutExpired:
        return dict(status="killed", obj="", bound="", nodes="", time=round(time.time() - t0, 1))
    m = re.search(r"RESULT (\S+) (\S+) (\S+) (\d+) ([\d.]+)", out)
    if not m:
        return dict(status="crash", obj="", bound="", nodes="", time=round(time.time() - t0, 1))
    return dict(status=m.group(1), obj=m.group(2), bound=m.group(3), nodes=m.group(4), time=round(time.time() - t0, 2))


def read_solu(path):
    """MIPLIB .solu: '=opt= name value', '=inf= name', '=best= name value'."""
    ref = {}
    if not path:
        return ref
    for line in open(path):
        f = line.split()
        if len(f) >= 2 and f[0] in ("=opt=", "=best=", "=inf="):
            ref[f[1]] = (f[0], float(f[2]) if len(f) > 2 else None)
    return ref


def check(res, ref):
    """WRONG if the answer contradicts the known optimum (minimization).

    =inf=: wrong when a solution is reported (finite objective) or the
    status is optimal / unbounded. =opt=: wrong when the solution beats the
    optimum (it cannot be feasible), when the bound cuts the optimum off,
    or when "optimal" is claimed farther than the 1e-4 gap tolerance.
    """
    if ref is None:
        return ""
    kind, val = ref
    st = res["status"]
    try:
        obj, bnd = float(res["obj"]), float(res["bound"])
    except ValueError:
        obj, bnd = math.inf, -math.inf
    if kind == "=inf=":
        return "WRONG" if (not math.isinf(obj) or st in ("optimal", "unbounded")) else ""
    if st == "infeasible":
        return "WRONG"
    if kind != "=opt=":
        return ""
    tol = 1e-4 * max(1.0, abs(val))  # MIPLIB values and solver tolerances differ at ~1e-5
    if not math.isinf(obj) and obj < val - tol:
        return "WRONG"  # better than the optimum: the solution is infeasible
    if not math.isinf(bnd) and bnd > val + tol:
        return "WRONG"  # the bound cuts off the optimum
    if st == "optimal" and obj - val > 2 * tol:
        return "WRONG"  # "optimal" outside the gap tolerance
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--limit", type=int, default=60)
    ap.add_argument("--out", default="miplib2017_results.csv")
    ap.add_argument("--solu", default="")
    ap.add_argument("--only", default="")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    files = sorted(glob.glob(os.path.join(a.dir, "*.mps.gz")))
    if a.only:
        keep = set(a.only.split(","))
        files = [f for f in files if os.path.basename(f)[:-7] in keep]
    ref = read_solu(a.solu)
    done = set()
    if os.path.exists(a.out):
        done = {(r["instance"], r["solver"]) for r in csv.DictReader(open(a.out))}
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=["instance", "solver", "status", "obj", "bound", "nodes", "time", "check"])
    if new:
        w.writeheader()
    tasks = [(path, s) for path in files for s in ("gost", "highs") if (os.path.basename(path)[:-7], s) not in done]
    print(f"{len(files)} instances, {len(tasks)} runs to do, limit {a.limit}s, {a.jobs} jobs", flush=True)

    def one(t):
        path, s = t
        name = os.path.basename(path)[:-7]
        r = run_gost(path, a.limit) if s == "gost" else run_highs(path, a.limit)
        r.update(instance=name, solver=s, check=check(r, ref.get(name)))
        return r

    with ThreadPoolExecutor(a.jobs) as ex:
        for k, r in enumerate(ex.map(one, tasks)):
            w.writerow(r)
            f.flush()
            print(f"[{k+1}/{len(tasks)}] {r['instance']:<28} {r['solver']:<5} {r['status']:<12} obj {r['obj']:<16} t {r['time']} {r['check']}", flush=True)


if __name__ == "__main__":
    main()
