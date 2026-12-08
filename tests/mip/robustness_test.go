package miptests

// Robustness tests of the MIP solver (session 19 review). Each test builds
// many small random pure-integer models whose optimum is known exactly by
// enumeration (bruteForce in mip_test.go), then checks one property of the
// solver against it. Every failure message carries the trial number and
// the seed so that the instance can be rebuilt.

import (
	"math"
	"math/rand"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"gost"
	"gost/mps"
)

// randInstance is a small pure-integer model: n variables with bounds
// [lo, up], rows lo ≤ a·x ≤ up (one side may be infinite), minimization of
// obj·x. Small enough to enumerate (at most 5^8 points).
type randInstance struct {
	n            int
	lo, up       []int
	obj          []float64
	rows         [][]float64
	rl, ru       []float64
	want         float64 // brute-force minimum
	feas         bool    // brute force found a feasible point
	bin          []bool  // variable declared Binary (bounds [0, 1])
	equalityRows int
}

// newRandInstance draws an instance; binaries and equality rows are mixed
// in so that presolve (doubletons, fixings) and the cover cuts have work.
func newRandInstance(rng *rand.Rand) *randInstance {
	in := &randInstance{n: 3 + rng.Intn(6)}
	mrows := 1 + rng.Intn(6)
	for j := 0; j < in.n; j++ {
		b := rng.Float64() < 0.3
		lo, up := rng.Intn(3)-1, 0
		if b {
			lo, up = 0, 1
		} else {
			up = lo + rng.Intn(5)
		}
		in.bin = append(in.bin, b)
		in.lo, in.up = append(in.lo, lo), append(in.up, up)
		in.obj = append(in.obj, float64(rng.Intn(21)-10))
	}
	// Rows are built around a hidden integer point x0 so that most
	// instances are feasible (85 %); the others get a random right-hand
	// side and are often infeasible.
	x0 := make([]float64, in.n)
	for j := range x0 {
		x0[j] = float64(in.lo[j] + rng.Intn(in.up[j]-in.lo[j]+1))
	}
	around := rng.Float64() < 0.85
	for i := 0; i < mrows; i++ {
		row := make([]float64, in.n)
		v := 0.0
		for j := range row {
			if rng.Float64() < 0.7 {
				row[j] = float64(rng.Intn(11) - 5)
				v += row[j] * x0[j]
			}
		}
		if !around {
			v = float64(rng.Intn(11) - 3)
		}
		var l, u float64
		switch rng.Intn(4) {
		case 0:
			l, u = math.Inf(-1), v+float64(rng.Intn(4))
		case 1:
			l, u = v-float64(rng.Intn(4)), math.Inf(1)
		case 2:
			l, u = v, v
			in.equalityRows++
		default:
			l, u = v-float64(rng.Intn(3)), v+float64(rng.Intn(3))
		}
		in.rows, in.rl, in.ru = append(in.rows, row), append(in.rl, l), append(in.ru, u)
	}
	in.want, in.feas = bruteForce(in.n, in.lo, in.up, in.obj, in.rows, in.rl, in.ru)
	return in
}

// build returns the model. sense = Maximize negates the objective (the
// optimum is then -want); scale multiplies the objective; rowScale[i]
// multiplies row i (both sides); perm permutes the variables (nil = none).
func (in *randInstance) build(sense gost.Sense, scale float64, rowScale []float64, perm []int) (*gost.Model, []gost.Var) {
	m := gost.NewModel("robust")
	vars := make([]gost.Var, in.n)
	order := perm
	if order == nil {
		order = make([]int, in.n)
		for j := range order {
			order[j] = j
		}
	}
	for _, j := range order { // add the variables in the permuted order
		typ := gost.Integer
		if in.bin[j] {
			typ = gost.Binary
		}
		vars[j] = m.AddVar(float64(in.lo[j]), float64(in.up[j]), 0, typ, "")
	}
	obj := gost.NewExpr()
	for j := 0; j < in.n; j++ {
		c := in.obj[j] * scale
		if sense == gost.Maximize {
			c = -c
		}
		obj.Add(c, vars[j])
	}
	m.SetObjective(obj, sense)
	for i, row := range in.rows {
		s := 1.0
		if rowScale != nil {
			s = rowScale[i]
		}
		e := gost.NewExpr()
		for j, a := range row {
			if a != 0 {
				e.Add(a*s, vars[j])
			}
		}
		l, u := in.rl[i]*s, in.ru[i]*s
		if s < 0 {
			l, u = u, l
		}
		m.AddRange(e, l, u, "")
	}
	return m, vars
}

// checkResult compares a result with the brute-force optimum. wantObj is
// the optimum in the model's own sense and scale.
func (in *randInstance) checkResult(t *testing.T, what string, trial int, r *gost.Result, wantObj float64, vars []gost.Var) {
	t.Helper()
	if !in.feas {
		if r.Status != gost.StatusInfeasible {
			t.Fatalf("%s trial %d: expected infeasible, got %v obj %v", what, trial, r.Status, r.Objective)
		}
		return
	}
	tol := 1e-6 * math.Max(1, math.Abs(wantObj))
	if r.Status != gost.StatusOptimal || math.Abs(r.Objective-wantObj) > tol {
		t.Fatalf("%s trial %d: got %v %v, want optimal %v", what, trial, r.Status, r.Objective, wantObj)
	}
	// The returned point must be integral, within bounds, feasible.
	x := make([]float64, in.n)
	for j, v := range vars {
		x[j] = r.Value(v)
		if math.Abs(x[j]-math.Round(x[j])) > 1e-6 || x[j] < float64(in.lo[j])-1e-6 || x[j] > float64(in.up[j])+1e-6 {
			t.Fatalf("%s trial %d: x_%d = %v not integral in [%d, %d]", what, trial, j, x[j], in.lo[j], in.up[j])
		}
	}
	for i, row := range in.rows {
		a := 0.0
		for j := range row {
			a += row[j] * x[j]
		}
		if a < in.rl[i]-1e-6 || a > in.ru[i]+1e-6 {
			t.Fatalf("%s trial %d: row %d activity %v outside [%v, %v]", what, trial, i, a, in.rl[i], in.ru[i])
		}
	}
}

// TestRandomParamCombinations solves each random instance with the eight
// on/off combinations of presolve, cuts and heuristics (strong branching
// off when heuristics are off) and checks every answer against the
// brute-force optimum. A feature that cuts off the optimum, or a postsolve
// that returns an infeasible point, shows up as a mismatch for that
// combination only.
func TestRandomParamCombinations(t *testing.T) {
	rng := rand.New(rand.NewSource(101))
	nfeas := 0
	defer func() { t.Logf("%d of 400 instances feasible", nfeas) }()
	for trial := 0; trial < 400; trial++ {
		in := newRandInstance(rng)
		if in.feas {
			nfeas++
		}
		for mask := 0; mask < 8; mask++ {
			m, vars := in.build(gost.Minimize, 1, nil, nil)
			p := gost.DefaultParams()
			p.RelGap = 1e-12
			p.Presolve, p.Cuts, p.Heuristics = mask&1 != 0, mask&2 != 0, mask&4 != 0
			if !p.Heuristics {
				p.StrongBranchCands = 0
			}
			r, _ := m.Solve(p)
			in.checkResult(t, "params "+[]string{"none", "P", "C", "PC", "H", "PH", "CH", "PCH"}[mask], trial, r, in.want, vars)
		}
	}
}

// TestRandomMaximizeAndScaling solves each instance as a maximization of
// -obj (the optimum must be -want), with the objective multiplied by
// 1e-3 and by 1e4, and with every row multiplied by a random factor in
// [1e-3, 1e3] of random sign (a ≤ row flips to ≥). None of these changes
// the integer optimum; a sign error in the Maximize path, an absolute
// tolerance applied to a scaled objective (gap test, cutoff, integral
// objective detection) or a bound flip error in row scaling shows up here.
func TestRandomMaximizeAndScaling(t *testing.T) {
	rng := rand.New(rand.NewSource(202))
	for trial := 0; trial < 400; trial++ {
		in := newRandInstance(rng)
		p := gost.DefaultParams()
		p.RelGap = 1e-12

		m, vars := in.build(gost.Maximize, 1, nil, nil)
		r, _ := m.Solve(p)
		in.checkResult(t, "maximize", trial, r, -in.want, vars)

		for _, s := range []float64{1e-3, 1e4} {
			m, vars = in.build(gost.Minimize, s, nil, nil)
			r, _ = m.Solve(p)
			in.checkResult(t, "objective scaled", trial, r, in.want*s, vars)
		}

		rs := make([]float64, len(in.rows))
		for i := range rs {
			rs[i] = math.Pow(10, -3+6*rng.Float64())
			if rng.Intn(2) == 0 {
				rs[i] = -rs[i]
			}
		}
		m, vars = in.build(gost.Minimize, 1, rs, nil)
		r, _ = m.Solve(p)
		in.checkResult(t, "rows scaled", trial, r, in.want, vars)
	}
}

// TestRandomPermutation adds the variables in a random order: the optimum
// value must not depend on the column order (index-based tie breaking in
// pricing, branching or presolve is allowed to change the solution, not
// its value).
func TestRandomPermutation(t *testing.T) {
	rng := rand.New(rand.NewSource(303))
	for trial := 0; trial < 300; trial++ {
		in := newRandInstance(rng)
		m, vars := in.build(gost.Minimize, 1, nil, rng.Perm(in.n))
		p := gost.DefaultParams()
		p.RelGap = 1e-12
		r, _ := m.Solve(p)
		in.checkResult(t, "permuted", trial, r, in.want, vars)
	}
}

// TestRandomLazyRows gives the solver only the first row of each instance
// and supplies all the rows through LazyConstraints (each candidate is
// checked and the violated rows are added). The optimum must be the one of
// the full model: this checks that lazy rows are honoured on every path
// that accepts a solution (heuristics, LP integral at a node, MIP start).
func TestRandomLazyRows(t *testing.T) {
	rng := rand.New(rand.NewSource(404))
	for trial := 0; trial < 300; trial++ {
		in := newRandInstance(rng)
		m := gost.NewModel("lazy")
		vars := make([]gost.Var, in.n)
		for j := range vars {
			typ := gost.Integer
			if in.bin[j] {
				typ = gost.Binary
			}
			vars[j] = m.AddVar(float64(in.lo[j]), float64(in.up[j]), in.obj[j], typ, "")
		}
		rowExpr := func(i int) *gost.Expr {
			e := gost.NewExpr()
			for j, a := range in.rows[i] {
				if a != 0 {
					e.Add(a, vars[j])
				}
			}
			return e
		}
		m.AddRange(rowExpr(0), in.rl[0], in.ru[0], "row0")
		added := make([]bool, len(in.rows))
		p := gost.DefaultParams()
		p.RelGap = 1e-12
		p.LazyConstraints = func(ctx *gost.ConstrContext) {
			for i := 1; i < len(in.rows); i++ {
				if added[i] {
					continue
				}
				a := 0.0
				for j, c := range in.rows[i] {
					a += c * ctx.Value(vars[j])
				}
				if a < in.rl[i]-1e-6 || a > in.ru[i]+1e-6 {
					ctx.AddRange(rowExpr(i), in.rl[i], in.ru[i], "lazy")
					added[i] = true
				}
			}
		}
		r, _ := m.Solve(p)
		in.checkResult(t, "lazy rows", trial, r, in.want, vars)
	}
}

// TestRandomMIPStarts gives each feasible instance a random start: the
// optimum itself, a random point of the box (usually infeasible), and a
// partial start (half the variables). Whatever the start, the optimum must
// not change, and an optimal start must be accepted.
func TestRandomMIPStarts(t *testing.T) {
	rng := rand.New(rand.NewSource(505))
	for trial := 0; trial < 300; trial++ {
		in := newRandInstance(rng)
		if !in.feas {
			continue
		}
		p := gost.DefaultParams()
		p.RelGap = 1e-12
		m, vars := in.build(gost.Minimize, 1, nil, nil)
		ref, _ := m.Solve(p)
		in.checkResult(t, "reference", trial, ref, in.want, vars)
		opt := ref.Values()

		m.SetStartValues(opt)
		r, _ := m.Solve(p)
		in.checkResult(t, "optimal start", trial, r, in.want, vars)
		if r.StartStatus != gost.StartAccepted {
			t.Fatalf("optimal start trial %d: start status %v (%s)", trial, r.StartStatus, r.StartInfo)
		}

		m.ClearStart()
		for j, v := range vars {
			m.SetStart(v, float64(in.lo[j]+rng.Intn(in.up[j]-in.lo[j]+1)))
		}
		r, _ = m.Solve(p)
		in.checkResult(t, "random start", trial, r, in.want, vars)

		m.ClearStart()
		for j, v := range vars {
			if rng.Intn(2) == 0 {
				m.SetStart(v, opt[j])
			}
		}
		r, _ = m.Solve(p)
		in.checkResult(t, "partial start", trial, r, in.want, vars)
	}
}

// TestRandomLimitsGiveValidBounds stops the search early (node limit 1, 3,
// 10; time limit 1 ms) and checks the contract of an unfinished solve:
// Bound never above the optimum (minimization), Objective never below it,
// a reported solution feasible, and Status optimal only if Objective is
// the optimum. Before session 18 a gap stop reported the incumbent as the
// bound; this test checks the other ways to stop.
func TestRandomLimitsGiveValidBounds(t *testing.T) {
	rng := rand.New(rand.NewSource(606))
	for trial := 0; trial < 300; trial++ {
		in := newRandInstance(rng)
		if !in.feas {
			continue
		}
		for _, lim := range []struct {
			nodes int
			time  time.Duration
		}{{1, 0}, {3, 0}, {10, 0}, {0, time.Millisecond}} {
			m, vars := in.build(gost.Minimize, 1, nil, nil)
			p := gost.DefaultParams()
			p.RelGap = 1e-12
			p.NodeLimit, p.TimeLimit = lim.nodes, lim.time
			r, _ := m.Solve(p)
			tol := 1e-6 * math.Max(1, math.Abs(in.want))
			if r.Bound > in.want+tol {
				t.Fatalf("limit %+v trial %d: bound %v above the optimum %v (status %v)", lim, trial, r.Bound, in.want, r.Status)
			}
			if r.HasSolution() {
				if r.Objective < in.want-tol {
					t.Fatalf("limit %+v trial %d: objective %v below the optimum %v", lim, trial, r.Objective, in.want)
				}
				for j, v := range vars {
					x := r.Value(v)
					if math.Abs(x-math.Round(x)) > 1e-6 || x < float64(in.lo[j])-1e-6 || x > float64(in.up[j])+1e-6 {
						t.Fatalf("limit %+v trial %d: x_%d = %v", lim, trial, j, x)
					}
				}
			}
			if r.Status == gost.StatusOptimal && math.Abs(r.Objective-in.want) > tol {
				t.Fatalf("limit %+v trial %d: status optimal with %v, optimum %v", lim, trial, r.Objective, in.want)
			}
		}
	}
}

// TestEdgeCaseModels solves small hand-written models at the edges of the
// API, each with its expected status and objective:
//   - an empty model (no variable): optimal 0 (+ offset);
//   - variables but no constraint: each variable at its best bound;
//   - an unbounded integer variable with no constraint: unbounded;
//   - an empty row 0 ≥ 1: infeasible; an empty row 0 ≤ 1: ignored;
//   - the same variable added twice to an expression: coefficients summed;
//   - an integer with fractional bounds [0.5, 2.7]: behaves as [1, 2];
//   - a variable fixed by its bounds (lo = up) in a row;
//   - free integer variables (both bounds infinite) tied by equalities;
//   - an LP-unbounded model with no integer point: infeasible, not unbounded;
//   - an objective constant (offset) with Maximize.
func TestEdgeCaseModels(t *testing.T) {
	type cs struct {
		name   string
		build  func() *gost.Model
		status gost.Status
		obj    float64
	}
	inf := gost.Inf
	cases := []cs{
		{"empty model", func() *gost.Model {
			m := gost.NewModel("empty")
			m.SetObjOffset(3)
			return m
		}, gost.StatusOptimal, 3},
		{"no constraint", func() *gost.Model {
			m := gost.NewModel("nocons")
			m.AddVar(-2, 5, 1, gost.Integer, "x")    // → -2
			m.AddVar(0, 4, -3, gost.Continuous, "y") // → 4
			return m
		}, gost.StatusOptimal, -2 - 12},
		{"unbounded integer", func() *gost.Model {
			m := gost.NewModel("unb")
			m.AddVar(0, inf, -1, gost.Integer, "x")
			return m
		}, gost.StatusUnbounded, 0},
		{"empty row infeasible", func() *gost.Model {
			m := gost.NewModel("emptyrow")
			m.AddVar(0, 1, 1, gost.Binary, "x")
			m.AddConstr(gost.NewExpr(), gost.GreaterEq, 1, "zero>=1")
			return m
		}, gost.StatusInfeasible, 0},
		{"empty row ignored", func() *gost.Model {
			m := gost.NewModel("emptyrow2")
			m.AddVar(0, 1, -1, gost.Binary, "x")
			m.AddConstr(gost.NewExpr(), gost.LessEq, 1, "zero<=1")
			return m
		}, gost.StatusOptimal, -1},
		{"duplicate terms", func() *gost.Model {
			m := gost.NewModel("dup")
			x := m.AddVar(0, 10, -1, gost.Integer, "x")
			m.AddConstr(gost.NewExpr().Add(1, x).Add(2, x), gost.LessEq, 7, "3x<=7") // x ≤ 2
			return m
		}, gost.StatusOptimal, -2},
		{"fractional integer bounds", func() *gost.Model {
			m := gost.NewModel("fracb")
			m.AddVar(0.5, 2.7, -1, gost.Integer, "x") // → 2
			m.AddVar(0.5, 2.7, 1, gost.Integer, "y")  // → 1
			return m
		}, gost.StatusOptimal, -1},
		{"fixed variable in a row", func() *gost.Model {
			m := gost.NewModel("fixed")
			x := m.AddVar(3, 3, 0, gost.Integer, "x")
			y := m.AddVar(0, 10, -1, gost.Integer, "y")
			m.AddConstr(gost.NewExpr().Add(1, x).Add(1, y), gost.LessEq, 7, "x+y<=7")
			return m
		}, gost.StatusOptimal, -4},
		{"free integers", func() *gost.Model {
			m := gost.NewModel("free")
			x := m.AddVar(-inf, inf, 1, gost.Integer, "x")
			y := m.AddVar(-inf, inf, 1, gost.Integer, "y")
			m.AddConstr(gost.NewExpr().Add(1, x).Add(-1, y), gost.Equal, 3, "x-y=3")
			m.AddConstr(gost.NewExpr().Add(1, y), gost.GreaterEq, -5, "y>=-5")
			return m
		}, gost.StatusOptimal, -7}, // y = -5, x = -2
		{"LP unbounded, no integer point", func() *gost.Model {
			m := gost.NewModel("unbinf")
			x := m.AddVar(0, inf, -1, gost.Integer, "x")
			y := m.AddVar(0, inf, 0, gost.Integer, "y")
			m.AddConstr(gost.NewExpr().Add(2, x).Add(-2, y), gost.Equal, 1, "2x-2y=1")
			return m
		}, gost.StatusInfeasible, 0},
		{"offset with maximize", func() *gost.Model {
			m := gost.NewModel("off")
			x := m.AddVar(0, 4, 0, gost.Integer, "x")
			m.SetObjective(gost.NewExpr().Add(2, x).AddConst(10), gost.Maximize)
			return m
		}, gost.StatusOptimal, 18},
	}
	for _, c := range cases {
		for _, pre := range []bool{true, false} {
			p := gost.DefaultParams()
			p.Presolve = pre
			p.TimeLimit = 10 * time.Second
			t0 := time.Now()
			r, err := c.build().Solve(p)
			if err != nil {
				t.Errorf("%s (presolve %v): error %v", c.name, pre, err)
				continue
			}
			if d := time.Since(t0); d > 2*time.Second {
				t.Errorf("%s (presolve %v): %v for a trivial model", c.name, pre, d.Round(time.Millisecond))
			}
			if r.Status != c.status || (c.status == gost.StatusOptimal && math.Abs(r.Objective-c.obj) > 1e-6) {
				t.Errorf("%s (presolve %v): got %v %v, want %v %v", c.name, pre, r.Status, r.Objective, c.status, c.obj)
			}
		}
	}
}

// TestRandomBinaryMedium solves larger pure-binary models (12 to 18
// variables, 2 to 6 rows mixing knapsack rows, covering rows Σ x ≥ 1 and
// a cardinality equality) whose optimum is still enumerable (2^18 points).
// At this size the cuts (covers, c-MIR), the heuristics (RENS, RINS,
// diving), reduced cost fixing and restarts all trigger, unlike on the
// tiny models above. Each instance is solved with the default parameters,
// without presolve, and without cuts; all three must give the enumerated
// optimum, maximizing a random profit.
func TestRandomBinaryMedium(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	rng := rand.New(rand.NewSource(707))
	for trial := 0; trial < 120; trial++ {
		n := 12 + rng.Intn(7)
		profit := make([]float64, n)
		for j := range profit {
			profit[j] = float64(5 + rng.Intn(60))
		}
		type row struct {
			a      []float64
			lo, up float64
		}
		var rows []row
		for k := 0; k < 1+rng.Intn(4); k++ { // knapsack rows, half capacity
			a := make([]float64, n)
			s := 0.0
			for j := range a {
				a[j] = float64(1 + rng.Intn(40))
				s += a[j]
			}
			rows = append(rows, row{a, math.Inf(-1), math.Floor(s * (0.3 + 0.4*rng.Float64()))})
		}
		if rng.Intn(2) == 0 { // a covering row on a random subset
			a := make([]float64, n)
			for j := range a {
				if rng.Float64() < 0.3 {
					a[j] = 1
				}
			}
			rows = append(rows, row{a, 1, math.Inf(1)})
		}
		if rng.Intn(3) == 0 { // a cardinality equality
			a := make([]float64, n)
			for j := range a {
				a[j] = 1
			}
			c := float64(2 + rng.Intn(n/2))
			rows = append(rows, row{a, c, c})
		}
		// Enumeration.
		best, feas := math.Inf(-1), false
		for mask := 0; mask < 1<<n; mask++ {
			ok := true
			for _, r := range rows {
				act := 0.0
				for j := 0; j < n; j++ {
					if mask>>j&1 == 1 {
						act += r.a[j]
					}
				}
				if act < r.lo-1e-9 || act > r.up+1e-9 {
					ok = false
					break
				}
			}
			if ok {
				v := 0.0
				for j := 0; j < n; j++ {
					if mask>>j&1 == 1 {
						v += profit[j]
					}
				}
				best, feas = math.Max(best, v), true
			}
		}
		for variant := 0; variant < 3; variant++ {
			m := gost.NewModel("binmed")
			x := make([]gost.Var, n)
			obj := gost.NewExpr()
			for j := range x {
				x[j] = m.AddVar(0, 1, 0, gost.Binary, "")
				obj.Add(profit[j], x[j])
			}
			m.SetObjective(obj, gost.Maximize)
			for _, r := range rows {
				e := gost.NewExpr()
				for j, a := range r.a {
					if a != 0 {
						e.Add(a, x[j])
					}
				}
				m.AddRange(e, r.lo, r.up, "")
			}
			p := gost.DefaultParams()
			p.RelGap = 1e-12
			switch variant {
			case 1:
				p.Presolve = false
			case 2:
				p.Cuts = false
			}
			res, _ := m.Solve(p)
			what := []string{"default", "no presolve", "no cuts"}[variant]
			if !feas {
				if res.Status != gost.StatusInfeasible {
					t.Fatalf("%s trial %d: got %v, want infeasible", what, trial, res.Status)
				}
				continue
			}
			if res.Status != gost.StatusOptimal || math.Abs(res.Objective-best) > 1e-6 {
				t.Fatalf("%s trial %d (n=%d, %d rows): got %v %v, want %v", what, trial, n, len(rows), res.Status, res.Objective, best)
			}
		}
	}
}

// TestConcurrentSolves runs independent solves in 8 goroutines at once
// (as examples/steinertsp does with its worker pool) and checks that each
// result equals the one of a sequential solve. Run with `go test -race`
// to detect package-level state written during a solve (statistics
// counters, debug hooks): a data race there would make concurrent solves
// non-deterministic or crash.
func TestConcurrentSolves(t *testing.T) {
	rng := rand.New(rand.NewSource(909))
	var ins []*randInstance
	for len(ins) < 32 {
		if in := newRandInstance(rng); in.feas {
			ins = append(ins, in)
		}
	}
	// Odd instances move their last row to a lazy constraint, so that the
	// re-solve statistics after added rows (mip.DynStats) are written by
	// concurrent solves too.
	solve := func(in *randInstance, lazy bool) float64 {
		m, vars := in.build(gost.Minimize, 1, nil, nil)
		p := gost.DefaultParams()
		p.RelGap = 1e-12
		if lazy {
			last := len(in.rows) - 1
			m2 := gost.NewModel("lazy")
			v2 := make([]gost.Var, in.n)
			for j := range v2 {
				typ := gost.Integer
				if in.bin[j] {
					typ = gost.Binary
				}
				v2[j] = m2.AddVar(float64(in.lo[j]), float64(in.up[j]), in.obj[j], typ, "")
			}
			expr := func(i int) *gost.Expr {
				e := gost.NewExpr()
				for j, a := range in.rows[i] {
					if a != 0 {
						e.Add(a, v2[j])
					}
				}
				return e
			}
			for i := 0; i < last; i++ {
				m2.AddRange(expr(i), in.rl[i], in.ru[i], "")
			}
			added := false
			p.LazyConstraints = func(ctx *gost.ConstrContext) {
				a := 0.0
				for j, c := range in.rows[last] {
					a += c * ctx.Value(v2[j])
				}
				if !added && (a < in.rl[last]-1e-6 || a > in.ru[last]+1e-6) {
					ctx.AddRange(expr(last), in.rl[last], in.ru[last], "lazy")
					added = true
				}
			}
			m, vars = m2, v2
		}
		_ = vars
		r, _ := m.Solve(p)
		return r.Objective
	}
	want := make([]float64, len(ins))
	for k, in := range ins {
		want[k] = solve(in, k%2 == 1)
	}
	got := make([]float64, len(ins))
	done := make(chan int)
	for w := 0; w < 8; w++ {
		go func(w int) {
			for k := w; k < len(ins); k += 8 {
				got[k] = solve(ins[k], k%2 == 1)
			}
			done <- w
		}(w)
	}
	for w := 0; w < 8; w++ {
		<-done
	}
	for k := range ins {
		if got[k] != want[k] || math.Abs(got[k]-ins[k].want) > 1e-6 {
			t.Errorf("instance %d: concurrent %v, sequential %v, optimum %v", k, got[k], want[k], ins[k].want)
		}
	}
}

// TestCutsValidAgainstOptimum solves MIPLIB 3 instances twice: once to get
// an optimal solution x*, then again with x* as Params.DebugSolution. With
// a debug solution the solver checks every cut it separates (covers,
// c-MIR, GMI) against x* and reports a cut that x* violates to the log
// ("DEBUG: invalid <kind> cut"). Root cuts are valid for every integer
// point, so any such report is a bug in a separator. This is the check
// that found the work-vector bug of finishCut (session 19, MIPLIB 2017
// benchmark), which no test on optimal values alone had caught.
func TestCutsValidAgainstOptimum(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	for _, name := range []string{"p0033", "p0201", "p0282", "p0548", "lseu", "misc03", "mod008", "stein27", "vpm1", "gt2", "dcmulti", "fiber", "qnet1", "egout", "khb05250", "bell5", "blend2", "rgn", "flugpl"} {
		m, err := mps.ReadFile(filepath.Join(testdata, name+".mps.gz"))
		if err != nil {
			t.Fatal(err)
		}
		p := gost.DefaultParams()
		p.RelGap = 1e-9
		p.TimeLimit = 30 * time.Second
		r, _ := m.Solve(p)
		if r.Status != gost.StatusOptimal {
			t.Errorf("%s: not solved (%v)", name, r.Status)
			continue
		}
		var log strings.Builder
		p.DebugSolution = r.Values()
		p.Log = &log
		m.Solve(p)
		for _, line := range strings.Split(log.String(), "\n") {
			if strings.HasPrefix(line, "DEBUG: invalid") {
				t.Errorf("%s: %s", name, line)
			}
		}
	}
}

// TestMIPLIB2017Regressions replays instances of the MIPLIB 2017 benchmark
// on which GoST once gave a wrong answer, with a short time limit: the
// answer may be unfinished, but its bound must not exceed the known
// optimum and its solution must not beat it.
//   - rmatr100-p10 (optimum 423): a work vector left set by finishCut
//     after an early return leaked into the next GMI cut; GoST reported
//     "optimal 454" after 2 s.
func TestMIPLIB2017Regressions(t *testing.T) {
	if testing.Short() {
		t.Skip("short mode")
	}
	for name, opt := range map[string]float64{"rmatr100-p10": 423} {
		m, err := mps.ReadFile(filepath.Join(testdata, name+".mps.gz"))
		if err != nil {
			t.Fatal(err)
		}
		p := gost.DefaultParams()
		p.TimeLimit = 8 * time.Second
		r, _ := m.Solve(p)
		tol := 1e-6 * math.Max(1, math.Abs(opt))
		if r.Bound > opt+tol || (r.HasSolution() && r.Objective < opt-tol) {
			t.Errorf("%s: %v objective %v bound %v, optimum %v", name, r.Status, r.Objective, r.Bound, opt)
		}
	}
}

// TestPresolveParallelRowsAndDuplicates exercises two presolve reductions
// (session 22) on enumerable models, solved with presolve on and off:
//   - parallel rows: every instance gets copies of some of its rows
//     multiplied by a random factor of either sign (1/3, -2, 7…) with
//     their own, possibly tighter, sides; the copies must be merged into
//     the original row without changing the optimum, and contradictory
//     copies must give "infeasible" (this found a presolve bug: a row
//     whose sides cross, lo > up, could be dropped as redundant);
//   - duplicate binary columns: set packing / partitioning models in which
//     several columns repeat with different costs; presolve fixes the
//     costlier duplicates to 0 only when a row forbids two of them at 1,
//     and the optimum must not change (including when duplicates may both
//     be 1, in a knapsack row with room for two).
func TestPresolveParallelRowsAndDuplicates(t *testing.T) {
	rng := rand.New(rand.NewSource(1001))
	factors := []float64{1.0 / 3, -2, 7, -0.5, 1}
	for trial := 0; trial < 300; trial++ {
		in := newRandInstance(rng)
		k := len(in.rows)
		for c := 0; c < k; c++ {
			if rng.Intn(2) == 0 {
				continue
			}
			f := factors[rng.Intn(len(factors))]
			row := make([]float64, in.n)
			for j, a := range in.rows[c] {
				row[j] = a * f
			}
			// sides of the copy: the original ones, sometimes tightened by
			// one unit on a finite side (in the original scale)
			l, u := in.rl[c], in.ru[c]
			if rng.Intn(3) == 0 && !math.IsInf(u, 1) {
				u--
			}
			if rng.Intn(3) == 0 && !math.IsInf(l, -1) {
				l++
			}
			l, u = l*f, u*f
			if f < 0 {
				l, u = u, l
			}
			in.rows, in.rl, in.ru = append(in.rows, row), append(in.rl, l), append(in.ru, u)
		}
		in.want, in.feas = bruteForce(in.n, in.lo, in.up, in.obj, in.rows, in.rl, in.ru)
		for _, pre := range []bool{true, false} {
			m, vars := in.build(gost.Minimize, 1, nil, nil)

			p := gost.DefaultParams()
			p.RelGap = 1e-12
			p.Presolve = pre
			r, _ := m.Solve(p)
			in.checkResult(t, map[bool]string{true: "parallel rows, presolve", false: "parallel rows, no presolve"}[pre], trial, r, in.want, vars)
		}
	}
	for trial := 0; trial < 200; trial++ {
		base := 4 + rng.Intn(5) // distinct columns, each repeated 1 to 3 times
		var cols [][]float64
		var cost []float64
		m := 2 + rng.Intn(4)
		for b := 0; b < base; b++ {
			col := make([]float64, m)
			for i := range col {
				if rng.Float64() < 0.5 {
					col[i] = 1
				}
			}
			for r := 0; r < 1+rng.Intn(3); r++ {
				cols = append(cols, col)
				cost = append(cost, float64(rng.Intn(20)-12))
			}
		}
		n := len(cols)
		if n > 14 {
			n = 14
			cols, cost = cols[:n], cost[:n]
		}
		rows := make([][]float64, m)
		rl, ru := make([]float64, m), make([]float64, m)
		for i := 0; i < m; i++ {
			rows[i] = make([]float64, n)
			for j := 0; j < n; j++ {
				rows[i][j] = cols[j][i]
			}
			switch rng.Intn(3) {
			case 0: // packing
				rl[i], ru[i] = math.Inf(-1), 1
			case 1: // partitioning
				rl[i], ru[i] = 1, 1
			default: // room for two: duplicates may both be 1
				rl[i], ru[i] = math.Inf(-1), 2
			}
		}
		lo, up := make([]int, n), make([]int, n)
		for j := range up {
			up[j] = 1
		}
		want, feas := bruteForce(n, lo, up, cost, rows, rl, ru)
		for _, pre := range []bool{true, false} {
			mod := gost.NewModel("dup")
			vars := make([]gost.Var, n)
			for j := range vars {
				vars[j] = mod.AddVar(0, 1, cost[j], gost.Binary, "")
			}
			for i := 0; i < m; i++ {
				e := gost.NewExpr()
				for j := 0; j < n; j++ {
					if rows[i][j] != 0 {
						e.Add(rows[i][j], vars[j])
					}
				}
				mod.AddRange(e, rl[i], ru[i], "")
			}
			p := gost.DefaultParams()
			p.RelGap = 1e-12
			p.Presolve = pre
			r, _ := mod.Solve(p)
			if !feas {
				if r.Status != gost.StatusInfeasible {
					t.Fatalf("duplicates trial %d (presolve %v): got %v, want infeasible", trial, pre, r.Status)
				}
				continue
			}
			if r.Status != gost.StatusOptimal || math.Abs(r.Objective-want) > 1e-6 {
				t.Fatalf("duplicates trial %d (presolve %v): got %v %v, want %v", trial, pre, r.Status, r.Objective, want)
			}
		}
	}
}

// TestTinyTimeLimits solves feasible instances with time limits of 1 µs
// to 1 ms, so that the limit falls at every possible point (presolve, root
// LP, feasibility pump, cuts, a node LP). Whatever is left unfinished, the
// answer must stay true: never "infeasible", "optimal" only at the
// optimum, the bound never above it. The outcome depends on timing: run
// under -race (slower), a similar loop caught a node whose LP stopped on
// the time limit being dropped as if pruned, which ended the search as
// "infeasible"; this test keeps watching for such paths.
func TestTinyTimeLimits(t *testing.T) {
	rng := rand.New(rand.NewSource(606))
	for trial := 0; trial < 300; trial++ {
		in := newRandInstance(rng)
		if !in.feas {
			continue
		}
		for _, d := range []time.Duration{time.Microsecond, 10 * time.Microsecond, 100 * time.Microsecond, time.Millisecond} {
			m, _ := in.build(gost.Minimize, 1, nil, nil)
			p := gost.DefaultParams()
			p.RelGap = 1e-12
			p.TimeLimit = d
			r, _ := m.Solve(p)
			tol := 1e-6 * math.Max(1, math.Abs(in.want))
			if r.Status == gost.StatusInfeasible ||
				(r.Status == gost.StatusOptimal && math.Abs(r.Objective-in.want) > tol) ||
				r.Bound > in.want+tol {
				t.Fatalf("trial %d, limit %v: %v objective %v bound %v, optimum %v", trial, d, r.Status, r.Objective, r.Bound, in.want)
			}
		}
	}
}
