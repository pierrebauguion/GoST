package bench

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"testing"
	"time"

	"gost"
)

// TestRelaxationGain measures what Model.NewRelaxation saves in a
// generation loop driven by the caller, against re-solving the model from
// scratch at every round (Model.Solve, a pure LP with presolve). Each loop
// is run twice on the same random instance with the same pricing or
// separation; the final objectives must agree.
//
//   - column generation: cutting stock (Gilmore–Gomory), one pattern per
//     round from an unbounded-knapsack DP on the duals;
//
//   - row generation: max c·x over a box, with the 20 most violated of
//     m hidden rows added per round.
//
//     GOST_RELAXBENCH=1 go test -run TestRelaxationGain -v ./tests/bench
func TestRelaxationGain(t *testing.T) {
	if os.Getenv("GOST_RELAXBENCH") == "" {
		t.Skip("set GOST_RELAXBENCH=1")
	}
	for _, n := range []int{50, 100, 200} {
		benchLoop(t, fmt.Sprintf("cutting stock, %d widths", n), func() loop { return cuttingStock(n, 7) })
	}
	for _, sz := range [][2]int{{100, 2000}, {200, 4000}, {400, 8000}} {
		benchLoop(t, fmt.Sprintf("row generation, %d vars, %d rows", sz[0], sz[1]), func() loop { return rowGen(sz[0], sz[1], 7) })
	}
}

// loop is one generation loop: the model, and the step that adds columns
// or rows from the current LP's duals and values (false when done).
type loop struct {
	m    *gost.Model
	step func(dual func(gost.Constr) float64, value func(gost.Var) float64) bool
}

func benchLoop(t *testing.T, name string, mk func() loop) {
	type res struct {
		obj          float64
		rounds, iter int
		d, lp        time.Duration
	}
	run := func(mode string) res {
		l := mk()
		var r res
		t0 := time.Now()
		var rel *gost.Relaxation
		if mode == "warm" {
			rel = l.m.NewRelaxation()
		}
		for {
			r.rounds++
			var dual func(gost.Constr) float64
			var value func(gost.Var) float64
			tl := time.Now()
			switch mode {
			case "warm":
				if st := rel.Solve(); st != gost.StatusOptimal {
					t.Fatalf("%s: %s", name, st)
				}
				r.iter += rel.Iterations()
				r.obj, dual, value = rel.Objective(), rel.Dual, rel.Value
			default: // "solve"
				p := gost.DefaultParams()
				s, _ := l.m.Solve(p)
				if s.Status != gost.StatusOptimal {
					t.Fatalf("%s: %s", name, s.Status)
				}
				r.iter += s.LPIters
				r.obj, dual, value = s.Objective, s.Dual, s.Value
			}
			r.lp += time.Since(tl)
			if !l.step(dual, value) {
				break
			}
		}
		r.d = time.Since(t0)
		return r
	}
	modes := []string{"solve", "warm"}
	out := map[string]res{}
	for _, md := range modes {
		out[md] = run(md)
	}
	c, w := out["solve"], out["warm"]
	if math.Abs(c.obj-w.obj) > 1e-6*(1+math.Abs(c.obj)) {
		t.Errorf("%s: objectives differ: %.9g (Solve) vs %.9g (Relaxation)", name, c.obj, w.obj)
	}
	t.Logf("%-38s rounds %4d/%4d  iterations %7d -> %6d (x%.1f)  LP time %8v -> %8v (x%.1f)  total %8v -> %8v (x%.1f)",
		name, c.rounds, w.rounds, c.iter, w.iter, float64(c.iter)/math.Max(1, float64(w.iter)),
		c.lp.Round(time.Millisecond), w.lp.Round(time.Millisecond), float64(c.lp)/float64(w.lp),
		c.d.Round(time.Millisecond), w.d.Round(time.Millisecond), float64(c.d)/float64(w.d))
}

// cuttingStock: rolls of length 10 000, n widths in [500, 5 000], demands
// in [10, 100]; starts with one trivial pattern per width.
func cuttingStock(n int, seed int64) loop {
	rng := rand.New(rand.NewSource(seed))
	const roll = 10000
	w := make([]int, n)
	for i := range w {
		w[i] = 500 + rng.Intn(4501)
	}
	m := gost.NewModel("cutting stock")
	dem := make([]gost.Constr, n)
	for i := range dem {
		dem[i] = m.AddConstr(gost.NewExpr(), gost.GreaterEq, float64(10+rng.Intn(91)), "")
	}
	for i := range dem {
		m.AddVarWithColumn(0, gost.Inf, 1, gost.Continuous, "", gost.NewColumn().Add(float64(roll/w[i]), dem[i]))
	}
	step := func(dual func(gost.Constr) float64, _ func(gost.Var) float64) bool {
		// Unbounded knapsack: best[c] = max Σ y_i a_i with Σ w_i a_i ≤ c.
		best := make([]float64, roll+1)
		from := make([]int, roll+1)
		for c := 1; c <= roll; c++ {
			best[c], from[c] = best[c-1], -1
			for i, wi := range w {
				if y := dual(dem[i]); wi <= c && y > 0 && best[c-wi]+y > best[c] {
					best[c], from[c] = best[c-wi]+y, i
				}
			}
		}
		if best[roll] <= 1+1e-9 {
			return false
		}
		a := make([]float64, n)
		for c := roll; c > 0; {
			if i := from[c]; i < 0 {
				c--
			} else {
				a[i]++
				c -= w[i]
			}
		}
		col := gost.NewColumn()
		for i, ai := range a {
			if ai > 0 {
				col.Add(ai, dem[i])
			}
		}
		m.AddVarWithColumn(0, gost.Inf, 1, gost.Continuous, "", col)
		return true
	}
	return loop{m, step}
}

// rowGen: max c·x, 0 ≤ x ≤ 10, subject to m hidden rows a·x ≤ b (a ≥ 0,
// so the box corner is cut off); the 20 most violated are added per round.
func rowGen(n, mRows int, seed int64) loop {
	rng := rand.New(rand.NewSource(seed))
	m := gost.NewModel("row generation")
	m.SetSense(gost.Maximize)
	x := make([]gost.Var, n)
	for j := range x {
		x[j] = m.AddVar(0, 10, 1+rng.Float64(), gost.Continuous, "")
	}
	type row struct {
		idx []int
		val []float64
		b   float64
	}
	rows := make([]row, mRows)
	for i := range rows {
		var r row
		s := 0.0
		for j := 0; j < n; j++ {
			if rng.Intn(10) == 0 {
				a := 1 + rng.Float64()
				r.idx = append(r.idx, j)
				r.val = append(r.val, a)
				s += a
			}
		}
		r.b = s * (2 + 6*rng.Float64())
		rows[i] = r
	}
	added := make([]bool, mRows)
	step := func(_ func(gost.Constr) float64, value func(gost.Var) float64) bool {
		type viol struct {
			i int
			v float64
		}
		var vs []viol
		for i, r := range rows {
			if added[i] {
				continue
			}
			act := 0.0
			for k, j := range r.idx {
				act += r.val[k] * value(x[j])
			}
			if act > r.b+1e-7 {
				vs = append(vs, viol{i, (act - r.b) / r.b})
			}
		}
		if len(vs) == 0 {
			return false
		}
		for k := 0; k < 20 && k < len(vs); k++ {
			b := k
			for l := k + 1; l < len(vs); l++ {
				if vs[l].v > vs[b].v {
					b = l
				}
			}
			vs[k], vs[b] = vs[b], vs[k]
			r := rows[vs[k].i]
			e := gost.NewExpr()
			for q, j := range r.idx {
				e.Add(r.val[q], x[j])
			}
			m.AddConstr(e, gost.LessEq, r.b, "")
			added[vs[k].i] = true
		}
		return true
	}
	return loop{m, step}
}
