#!/usr/bin/env python3
"""Summary of a miplib2017.py run: solved counts, shifted geometric mean of
times (shift 10 s, as in the MIPLIB and Mittelmann benchmarks; unsolved
instances count at the time limit), final gaps, wrong answers.

    python3 tests/bench/miplib2017_report.py results.csv --solu FILE --limit 60
"""
import argparse, csv, math, sys, os
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import miplib2017 as bench


def gap(obj, bnd):
    """Primal-dual gap as MIPLIB defines it: |obj - bnd| / max(|obj|, |bnd|), 1 if no solution."""
    if math.isinf(obj) or math.isnan(obj):
        return 1.0
    if obj == bnd:
        return 0.0
    if obj * bnd < 0:
        return 1.0
    return min(1.0, abs(obj - bnd) / max(abs(obj), abs(bnd)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--solu", default="")
    ap.add_argument("--limit", type=float, default=60)
    a = ap.parse_args()
    ref = bench.read_solu(a.solu)
    rows = defaultdict(dict)
    for r in csv.DictReader(open(a.csv)):
        rows[r["instance"]][r["solver"]] = r
    both = [n for n in rows if len(rows[n]) == 2]
    print(f"{len(both)} instances run by both solvers\n")
    stats = {}
    for s in ("gost", "highs"):
        solved, wrong, nosol, logsum, gaps, crash = 0, [], 0, 0.0, [], []
        for n in both:
            r = rows[n][s]
            st = r["status"]
            try:
                obj, bnd = float(r["obj"]), float(r["bound"])
            except ValueError:
                obj, bnd = math.inf, -math.inf
            ok = st in ("optimal", "infeasible")
            c = bench.check(r, ref.get(n))
            if c:
                wrong.append(n)
                ok = False
            solved += ok
            t = float(r["time"]) if ok else a.limit
            logsum += math.log(min(t, a.limit) + 10)
            if st in ("crash", "memory", "killed", "noresult"):
                crash.append(f"{n} ({st})")
            if not ok:
                if math.isinf(obj):
                    nosol += 1
                gaps.append(gap(obj, bnd))
        sgm = math.exp(logsum / len(both)) - 10
        stats[s] = dict(solved=solved, sgm=sgm, wrong=wrong, nosol=nosol, gaps=gaps, crash=crash)
        print(f"{s:6} solved {solved:3d}/{len(both)}  shifted geo. mean {sgm:6.1f} s  "
              f"unsolved without solution {nosol:3d}  mean final gap of unsolved {100*sum(gaps)/max(1,len(gaps)):5.1f} %  "
              f"wrong {len(wrong)} {wrong}  crashes {crash}")
    # head to head
    gs = sum(1 for n in both if rows[n]["gost"]["status"] in ("optimal", "infeasible") and not bench.check(rows[n]["gost"], ref.get(n)))
    hs_only = [n for n in both if rows[n]["highs"]["status"] in ("optimal", "infeasible") and rows[n]["gost"]["status"] not in ("optimal", "infeasible")]
    gs_only = [n for n in both if rows[n]["gost"]["status"] in ("optimal", "infeasible") and rows[n]["highs"]["status"] not in ("optimal", "infeasible")]
    print(f"\nsolved by HiGHS only: {len(hs_only)}; by GoST only: {len(gs_only)} {gs_only}")
    common = [n for n in both if rows[n]["gost"]["status"] in ("optimal", "infeasible") and rows[n]["highs"]["status"] in ("optimal", "infeasible")]
    if common:
        lr = sum(math.log((float(rows[n]["gost"]["time"]) + 1) / (float(rows[n]["highs"]["time"]) + 1)) for n in common) / len(common)
        print(f"solved by both: {len(common)}; GoST / HiGHS time ratio (geo. mean, +1 s) {math.exp(lr):.2f}")


if __name__ == "__main__":
    main()
