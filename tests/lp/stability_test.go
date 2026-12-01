package lptests

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"testing"
	"time"

	_ "gost" // fills internal/testhooks
	"gost/internal/problem"
	"gost/internal/simplex"
	"gost/internal/testhooks"
	"gost/mps"
)

// LP numerical-stability harness.
//
//	GOST_STAB=<ref.json> GOST_STABDIRS=<dir1>:<dir2> go test -run TestLPStability -v .
//
// ref.json maps an instance name to the reference {"status", "obj"} (from
// HiGHS). Each LP (continuous relaxation for MIP files) is solved from the
// slack basis and checked in the original units: status, objective, primal
// feasibility (bounds and rows), dual feasibility (sign of the reduced
// costs at the bounds) and consistency of the reduced costs with the duals
// (d = c - A^T y recomputed from the matrix). GOST_STABSCALE=k additionally
// rescales rows and columns by random powers of 10 up to 10^k (badly
// scaled variants of the same LPs; the reference objective is unchanged).
func TestLPStability(t *testing.T) {
	refPath := os.Getenv("GOST_STAB")
	if refPath == "" {
		t.Skip()
	}
	var ref map[string]struct {
		Status string
		Obj    float64
	}
	data, err := os.ReadFile(refPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &ref); err != nil {
		t.Fatal(err)
	}
	files := map[string]string{}
	for _, dir := range strings.Split(os.Getenv("GOST_STABDIRS"), ":") {
		for _, pat := range []string{"*.mps", "*.mps.gz"} {
			fs, _ := filepath.Glob(filepath.Join(dir, pat))
			for _, f := range fs {
				name := strings.TrimSuffix(strings.TrimSuffix(filepath.Base(f), ".gz"), ".mps")
				if _, ok := files[name]; !ok {
					files[name] = f
				}
			}
		}
	}
	var names []string
	for n := range ref {
		if _, ok := files[n]; ok {
			names = append(names, n)
		}
	}
	sort.Strings(names)
	if only := os.Getenv("GOST_ONLY"); only != "" {
		names = strings.Split(only, ",")
	}
	scaleExp := envInt("GOST_STABSCALE", 0)
	var cut float64
	fmt.Sscan(os.Getenv("GOST_STABCUT"), &cut)
	limit := time.Duration(envInt("GOST_STABLIMIT", 120)) * time.Second
	bad := 0
	for _, name := range names {
		m, err := mps.ReadFile(files[name])
		if err != nil {
			t.Fatal(err)
		}
		r := ref[name]
		c := stabCheck(testhooks.ToProblem(m), name, strings.ToLower(r.Status), r.Obj, scaleExp, cut, limit, 1e-6)
		if c.flag != "" {
			bad++
		}
		t.Log(c.line)
	}
	t.Logf("%d of %d instances flagged", bad, len(names))
}

// addObjCut appends the row c x <= rhs.
func addObjCut(p *problem.Problem, rhs float64) {
	m := p.NumRows
	var start []int
	var idx []int
	var val []float64
	for j := 0; j < p.NumCols; j++ {
		start = append(start, len(idx))
		idx = append(idx, p.RowIdx[p.ColStart[j]:p.ColStart[j+1]]...)
		val = append(val, p.Val[p.ColStart[j]:p.ColStart[j+1]]...)
		if p.Obj[j] != 0 {
			idx = append(idx, m)
			val = append(val, p.Obj[j])
		}
	}
	start = append(start, len(idx))
	p.ColStart, p.RowIdx, p.Val = start, idx, val
	p.RowLo = append(p.RowLo, math.Inf(-1))
	p.RowUp = append(p.RowUp, rhs)
	p.NumRows++
}

// stabResult is the outcome of stabCheck.
type stabResult struct {
	flag string // "" when the solve is correct and accurate
	line string // one-line report
}

// stabCheck solves a variant of p (rows and columns rescaled by random
// powers of 10 up to 10^scaleExp; objective cut c x <= z* - cut(1+|z*|):
// infeasible for cut > 0, same optimum for cut < 0) and checks the result
// against the reference status and objective: status, objective (relative
// objTol), relative primal violations, dual infeasibility and consistency.
func stabCheck(p *problem.Problem, name, want string, refObj float64, scaleExp int, cut float64, limit time.Duration, objTol float64) stabResult {
	if scaleExp > 0 {
		rescale(p, scaleExp, int64(len(name)))
	}
	if cut != 0 && want == "optimal" {
		addObjCut(p, refObj-p.Offset-cut*(1+math.Abs(refObj)))
		if cut > 0 {
			want = "infeasible"
		}
	}
	t0 := time.Now()
	lp := simplex.New(p.NumCols, p.NumRows, p.Obj, p.Lo, p.Up, p.ColStart, p.RowIdx, p.Val, p.RowLo, p.RowUp)
	lp.Deadline = t0.Add(limit)
	lp.Debug = os.Getenv("GOST_LPDEBUG") != ""
	st := lp.Solve()
	el := time.Since(t0)
	x := make([]float64, p.NumCols)
	lp.Primal(x)
	obj := p.ObjValue(x)
	pb, pr := p.RelViolation(x)
	dv, dc := dualCheck(p, lp, x)
	got := st.String()
	relObj := math.Abs(obj-refObj) / math.Max(1, math.Abs(refObj))
	flag := ""
	switch {
	case got != want:
		flag = "STATUS"
	case got == "optimal" && relObj > objTol:
		flag = "OBJ"
	case got == "optimal" && (pb > 1e-6 || pr > 1e-6):
		flag = "PRIMAL"
	case got == "optimal" && (dv > 1e-6 || dc > 1e-6):
		flag = "DUAL"
	}
	q := lp.Quality()
	qs := fmt.Sprintf(" gap=%.0e", q.Gap)
	if q.Tightened > 0 {
		qs += fmt.Sprintf(" [tightened %d]", q.Tightened)
	}
	line := fmt.Sprintf("%-10s %-18s obj=%-16.10g rel=%.1e pviol=%.1e/%.1e dviol=%.1e dcons=%.1e it=%d %.2fs %s%s",
		name, got, obj, relObj, pb, pr, dv, dc, lp.TotalIter, el.Seconds(), flag, qs)
	return stabResult{flag, line}
}

// TestLPStabilityQuick runs the stability checks on the LPs of testdata
// (references of lp_test.go, 1e-4 accuracy): as given, with rows and
// columns rescaled by up to 10^±3, and with objective cuts that make them
// infeasible or leave the optimum unchanged.
func TestLPStabilityQuick(t *testing.T) {
	names := make([]string, 0, len(lpOpt))
	for n := range lpOpt {
		names = append(names, n)
	}
	sort.Strings(names)
	for _, v := range []struct {
		scale int
		cut   float64
	}{{0, 0}, {3, 0}, {0, 1e-3}, {0, -1e-3}, {3, 1e-3}, {3, -1e-3}} {
		for _, name := range names {
			m, err := mps.ReadFile(filepath.Join(testdata, name+".mps.gz"))
			if err != nil {
				t.Fatal(err)
			}
			c := stabCheck(testhooks.ToProblem(m), name, "optimal", lpOpt[name], v.scale, v.cut, 60*time.Second, 1e-4)
			if c.flag != "" {
				t.Errorf("scale 10^%d, cut %g: %s", v.scale, v.cut, c.line)
			}
		}
	}
}

// dualCheck returns the largest dual infeasibility (reduced costs of the
// wrong sign at the bounds, relative to 1+|c|_inf) and the largest
// inconsistency between the reported reduced costs and c - A^T y.
func dualCheck(p *problem.Problem, lp *simplex.LP, x []float64) (viol, cons float64) {
	n, m := p.NumCols, p.NumRows
	cmax := 0.0
	for _, c := range p.Obj {
		cmax = math.Max(cmax, math.Abs(c))
	}
	y := make([]float64, m)
	act := make([]float64, m)
	for i := 0; i < m; i++ {
		y[i] = lp.Dual(i)
	}
	const ptol = 1e-7
	debug := os.Getenv("GOST_STABDEBUG") != ""
	check := func(v, l, u, d float64) {
		if l == u {
			return // fixed: the reduced cost may have any sign
		}
		before := viol
		if v > l+ptol*(1+math.Abs(l)) && d > 0 {
			viol = math.Max(viol, d/(1+cmax))
		}
		if v < u-ptol*(1+math.Abs(u)) && d < 0 {
			viol = math.Max(viol, -d/(1+cmax))
		}
		if debug && viol > before && viol > 1e-6 {
			fmt.Printf("dual viol %.2e: value %.10g bounds [%g, %g] d %.3e\n", viol, v, l, u, d)
		}
	}
	for j := 0; j < n; j++ {
		d := p.Obj[j]
		for k := p.ColStart[j]; k < p.ColStart[j+1]; k++ {
			d -= p.Val[k] * y[p.RowIdx[k]]
			act[p.RowIdx[k]] += p.Val[k] * x[j]
		}
		cons = math.Max(cons, math.Abs(d-lp.ReducedCost(j))/(1+cmax))
		check(x[j], p.Lo[j], p.Up[j], d)
	}
	// Logical of row i: A x - r = 0, r in [RowLo, RowUp], reduced cost y_i.
	for i := 0; i < m; i++ {
		check(act[i], p.RowLo[i], p.RowUp[i], y[i])
	}
	return
}

// rescale multiplies rows and columns by random powers of 10 in
// [10^-k, 10^k] (deterministic per instance). The optimal objective is
// unchanged.
func rescale(p *problem.Problem, k int, seed int64) {
	s := uint64(seed*2654435761 + 1)
	rnd := func() float64 {
		s ^= s << 13
		s ^= s >> 7
		s ^= s << 17
		return math.Pow(10, float64(int(s%uint64(2*k+1))-k))
	}
	rs := make([]float64, p.NumRows)
	for i := range rs {
		rs[i] = rnd()
		p.RowLo[i] *= rs[i]
		p.RowUp[i] *= rs[i]
	}
	for j := 0; j < p.NumCols; j++ {
		cs := rnd() // x_j = cs * x'_j
		p.Obj[j] *= cs
		p.Lo[j] /= cs
		p.Up[j] /= cs
		for q := p.ColStart[j]; q < p.ColStart[j+1]; q++ {
			p.Val[q] *= rs[p.RowIdx[q]] * cs
		}
	}
}

func envInt(name string, def int) int {
	var v int
	if _, err := fmt.Sscan(os.Getenv(name), &v); err == nil {
		return v
	}
	return def
}
