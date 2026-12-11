package lptests

import (
	"math"
	"math/rand"
	"testing"

	"gost"
)

// TestRelaxationIncremental checks Model.NewRelaxation: a random LP is
// built in pieces, and between solves the test adds columns (with
// coefficients in existing rows, as in column generation), adds rows (as in
// row generation), changes bounds and objective coefficients, and
// sometimes flips the sense. After every change the warm-started
// Relaxation must give the same status and objective as a fresh solve of
// the model (SolveRelaxation), its reduced costs must equal
// c_j − Σ_i a_ij·y_i with its duals, and over all solves the warm starts
// must take fewer simplex iterations than the fresh solves.
func TestRelaxationIncremental(t *testing.T) {
	rng := rand.New(rand.NewSource(2026))
	warmIt, coldIt, solves, optimal := 0, 0, 0, 0
	for trial := 0; trial < 60; trial++ {
		n0, m0 := 5+rng.Intn(20), 3+rng.Intn(10)
		m := gost.NewModel("incremental")
		if rng.Intn(2) == 0 {
			m.SetSense(gost.Maximize)
		}
		x0 := map[int]float64{} // a point that the rows hold at
		var vars []gost.Var
		addVar := func(col *gost.Column) gost.Var {
			lo := float64(rng.Intn(5) - 2)
			v := m.AddVarWithColumn(lo, lo+float64(1+rng.Intn(10)), float64(rng.Intn(21)-10), gost.Continuous, "", col)
			x0[v.Index()] = lo + rng.Float64()
			vars = append(vars, v)
			return v
		}
		for j := 0; j < n0; j++ {
			addVar(nil)
		}
		var rows []gost.Constr
		addRow := func() {
			e := gost.NewExpr()
			act := 0.0
			for _, v := range vars {
				if rng.Intn(3) == 0 {
					a := float64(rng.Intn(11) - 5)
					e.Add(a, v)
					act += a * x0[v.Index()]
				}
			}
			switch rng.Intn(3) {
			case 0:
				rows = append(rows, m.AddConstr(e, gost.LessEq, act+float64(rng.Intn(4)), ""))
			case 1:
				rows = append(rows, m.AddConstr(e, gost.GreaterEq, act-float64(rng.Intn(4)), ""))
			default:
				rows = append(rows, m.AddRange(e, act-float64(rng.Intn(3)), act+float64(rng.Intn(3)), ""))
			}
		}
		for i := 0; i < m0; i++ {
			addRow()
		}
		rel := m.NewRelaxation()
		for round := 0; round < 12; round++ {
			if round > 0 {
				switch rng.Intn(6) {
				case 0, 1: // column generation: new columns in existing rows
					for k := 1 + rng.Intn(4); k > 0; k-- {
						col := gost.NewColumn()
						for _, c := range rows {
							if rng.Intn(3) == 0 {
								col.Add(float64(rng.Intn(11)-5), c)
							}
						}
						addVar(col)
					}
				case 2: // row generation
					for k := 1 + rng.Intn(3); k > 0; k-- {
						addRow()
					}
				case 3: // bounds (may make the LP infeasible)
					v := vars[rng.Intn(len(vars))]
					lo := float64(rng.Intn(7) - 3)
					m.SetBounds(v, lo, lo+float64(rng.Intn(6)))
				case 4: // costs
					for k := 1 + rng.Intn(3); k > 0; k-- {
						m.SetObjCoef(vars[rng.Intn(len(vars))], float64(rng.Intn(21)-10))
					}
				default: // sense
					if m.GetSense() == gost.Minimize {
						m.SetSense(gost.Maximize)
					} else {
						m.SetSense(gost.Minimize)
					}
				}
			}
			st := rel.Solve()
			fresh := m.SolveRelaxation()
			solves++
			warmIt += rel.Iterations()
			coldIt += fresh.Iterations
			if (st == gost.StatusOptimal) != (fresh.Status == "optimal") {
				t.Fatalf("trial %d round %d: warm %s, fresh %s", trial, round, st, fresh.Status)
			}
			if st != gost.StatusOptimal {
				continue
			}
			optimal++
			if d := math.Abs(rel.Objective() - fresh.Objective); d > 1e-7*(1+math.Abs(fresh.Objective)) {
				t.Fatalf("trial %d round %d: warm objective %.10g, fresh %.10g", trial, round, rel.Objective(), fresh.Objective)
			}
			// d_j = c_j − Σ_i a_ij y_i, from the model's own data.
			red := make([]float64, m.NumVars())
			for j := range red {
				_, _, _, c, _ := m.VarInfo(m.VarByIndex(j))
				red[j] = c
			}
			for i := 0; i < m.NumConstrs(); i++ {
				c := m.ConstrByIndex(i)
				_, _, _, vs, as := m.ConstrInfo(c)
				for k, v := range vs {
					red[v.Index()] -= as[k] * rel.Dual(c)
				}
			}
			for j, dj := range red {
				if got := rel.ReducedCost(m.VarByIndex(j)); math.Abs(got-dj) > 1e-6*(1+math.Abs(dj)) {
					t.Fatalf("trial %d round %d: reduced cost of x%d %.10g, c − Aᵀy gives %.10g", trial, round, j, got, dj)
				}
			}
		}
	}
	t.Logf("%d solves (%d optimal): %d iterations warm, %d fresh", solves, optimal, warmIt, coldIt)
	if optimal < solves/2 {
		t.Fatalf("only %d of %d solves optimal", optimal, solves)
	}
	if warmIt >= coldIt {
		t.Fatalf("warm starts took %d iterations, fresh solves %d", warmIt, coldIt)
	}
}
