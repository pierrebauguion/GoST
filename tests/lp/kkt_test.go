package lptests

// Optimality certificates for the LP solver (session 19 review).

import (
	"math"
	"math/rand"
	"testing"

	"gost"
)

// TestRandomLPCertificates solves random LPs and checks each answer with
// an independent optimality certificate built only from what the API
// returns (Value, Dual, ReducedCost), in the model's own units and sense:
//
//  1. primal feasibility: bounds and row sides hold (relative 1e-7);
//  2. the reduced costs are consistent: d_j = c_j − Σ_i a_ij y_i;
//  3. dual feasibility and complementary slackness: in a minimization a
//     variable strictly inside its bounds has d_j = 0, one at its lower
//     bound d_j ≥ 0, at its upper bound d_j ≤ 0 (a fixed variable is
//     free); a row strictly inside its sides has y_i = 0, one at its lower
//     side y_i ≥ 0, at its upper side y_i ≤ 0; in a maximization the
//     signs are reversed;
//  4. strong duality: the objective equals the dual objective
//     Σ_i y_i·(active side) + Σ_j d_j·(active bound) + offset.
//
// Together these prove optimality without trusting the solver. The LPs
// mix free, one-sided, boxed, fixed and negative-bounded variables, and
// ≤, ≥, = and ranged rows; they are built around a random point so that
// most are feasible, with every variable bounded on the side that the
// objective pushes, so that most are bounded. Each LP is also solved with
// its rows scaled by random powers of ten (1e-4 to 1e4, random sign): the
// certificate must hold in the scaled model's units, which catches duals
// returned in the solver's internal (scaled) units. Infeasible and
// unbounded answers are counted; at least 90 % must be optimal.
func TestRandomLPCertificates(t *testing.T) {
	rng := rand.New(rand.NewSource(808))
	solved := 0
	const trials = 400
	for trial := 0; trial < trials; trial++ {
		n, m := 3+rng.Intn(30), 2+rng.Intn(20)
		sense := gost.Minimize
		if rng.Intn(2) == 0 {
			sense = gost.Maximize
		}
		x0 := make([]float64, n)
		lo, up, c := make([]float64, n), make([]float64, n), make([]float64, n)
		for j := 0; j < n; j++ {
			x0[j] = float64(rng.Intn(21) - 10)
			c[j] = float64(rng.Intn(21) - 10)
			push := c[j] // the direction the objective improves in is -c (min) or +c (max)
			if sense == gost.Maximize {
				push = -c[j]
			}
			lo[j], up[j] = math.Inf(-1), math.Inf(1)
			switch rng.Intn(5) {
			case 0: // bounded only where the objective pushes
				if push > 0 {
					lo[j] = x0[j] - float64(rng.Intn(5))
				} else {
					up[j] = x0[j] + float64(rng.Intn(5))
				}
			case 1:
				lo[j], up[j] = x0[j]-float64(rng.Intn(5)), x0[j]+float64(rng.Intn(5))
			case 2:
				lo[j], up[j] = x0[j], x0[j] // fixed
			case 3:
				lo[j] = x0[j] - float64(rng.Intn(5))
				up[j] = lo[j] + 20
			default:
				if c[j] == 0 {
					break // free variable with no cost
				}
				lo[j], up[j] = x0[j]-10, x0[j]+10
			}
		}
		A := make([][]float64, m)
		rl, ru := make([]float64, m), make([]float64, m)
		for i := 0; i < m; i++ {
			A[i] = make([]float64, n)
			v := 0.0
			for j := 0; j < n; j++ {
				if rng.Float64() < 0.4 {
					A[i][j] = float64(rng.Intn(19) - 9)
					v += A[i][j] * x0[j]
				}
			}
			switch rng.Intn(4) {
			case 0:
				rl[i], ru[i] = math.Inf(-1), v+float64(rng.Intn(6))
			case 1:
				rl[i], ru[i] = v-float64(rng.Intn(6)), math.Inf(1)
			case 2:
				rl[i], ru[i] = v, v
			default:
				rl[i], ru[i] = v-float64(rng.Intn(6)), v+float64(rng.Intn(6))
			}
		}
		offset := float64(rng.Intn(7) - 3)
		for _, scaled := range []bool{false, true} {
			rs := make([]float64, m)
			for i := range rs {
				rs[i] = 1
				if scaled {
					rs[i] = math.Pow(10, float64(rng.Intn(9)-4))
					if rng.Intn(2) == 0 {
						rs[i] = -rs[i]
					}
				}
			}
			mod := gost.NewModel("lpcert")
			vars := make([]gost.Var, n)
			for j := range vars {
				vars[j] = mod.AddVar(lo[j], up[j], c[j], gost.Continuous, "")
			}
			mod.SetSense(sense)
			mod.SetObjOffset(offset)
			cons := make([]gost.Constr, m)
			sA := make([][]float64, m) // the scaled rows, as the model holds them
			sl, su := make([]float64, m), make([]float64, m)
			for i := 0; i < m; i++ {
				sA[i] = make([]float64, n)
				e := gost.NewExpr()
				for j, a := range A[i] {
					if a != 0 {
						sA[i][j] = a * rs[i]
						e.Add(sA[i][j], vars[j])
					}
				}
				sl[i], su[i] = rl[i]*rs[i], ru[i]*rs[i]
				if rs[i] < 0 {
					sl[i], su[i] = su[i], sl[i]
				}
				cons[i] = mod.AddRange(e, sl[i], su[i], "")
			}
			r, err := mod.Solve(gost.DefaultParams())
			if err != nil {
				t.Fatal(err)
			}
			if r.Status != gost.StatusOptimal {
				continue
			}
			if !scaled {
				solved++
			}
			sgn := 1.0 // minimization signs; reversed for a maximization
			if sense == gost.Maximize {
				sgn = -1
			}
			x := make([]float64, n)
			y := make([]float64, m)
			d := make([]float64, n)
			for j, v := range vars {
				x[j], d[j] = r.Value(v), r.ReducedCost(v)
			}
			for i, cn := range cons {
				y[i] = r.Dual(cn)
			}
			fail := func(format string, args ...any) {
				t.Helper()
				t.Fatalf("trial %d (scaled %v, %v, n=%d m=%d): "+format, append([]any{trial, scaled, sense, n, m}, args...)...)
			}
			const tol = 1e-7
			near := func(a, b float64) bool { return math.Abs(a-b) <= tol*(1+math.Abs(a)+math.Abs(b)) }
			obj := offset
			for j := 0; j < n; j++ {
				obj += c[j] * x[j]
				if x[j] < lo[j]-tol*(1+math.Abs(lo[j])) || x[j] > up[j]+tol*(1+math.Abs(up[j])) {
					fail("x_%d = %v outside [%v, %v]", j, x[j], lo[j], up[j])
				}
			}
			if !near(obj, r.Objective) {
				fail("objective %v, recomputed %v", r.Objective, obj)
			}
			dualObj := offset
			for i := 0; i < m; i++ {
				act, mag := 0.0, 0.0
				for j := 0; j < n; j++ {
					act += sA[i][j] * x[j]
					mag = math.Max(mag, math.Abs(sA[i][j]*x[j]))
				}
				rt := tol * (1 + mag + math.Abs(sl[i]) + math.Abs(su[i]))
				if !math.IsInf(sl[i], -1) && act < sl[i]-rt || !math.IsInf(su[i], 1) && act > su[i]+rt {
					fail("row %d activity %v outside [%v, %v]", i, act, sl[i], su[i])
				}
				atLo := !math.IsInf(sl[i], -1) && math.Abs(act-sl[i]) <= rt
				atUp := !math.IsInf(su[i], 1) && math.Abs(act-su[i]) <= rt
				yt := 1e-6 * (1 + math.Abs(y[i]))
				switch {
				case atLo && atUp: // equality: free sign
				case atLo:
					if sgn*y[i] < -yt {
						fail("row %d at its lower side with dual %v", i, y[i])
					}
				case atUp:
					if sgn*y[i] > yt {
						fail("row %d at its upper side with dual %v", i, y[i])
					}
				default:
					if math.Abs(y[i]) > yt {
						fail("row %d inactive (activity %v in [%v, %v]) with dual %v", i, act, sl[i], su[i], y[i])
					}
				}
				switch {
				case atLo:
					dualObj += y[i] * sl[i]
				case atUp:
					dualObj += y[i] * su[i]
				default:
					dualObj += y[i] * act
				}
			}
			for j := 0; j < n; j++ {
				dj := c[j]
				for i := 0; i < m; i++ {
					dj -= sA[i][j] * y[i]
				}
				if math.Abs(dj-d[j]) > 1e-6*(1+math.Abs(dj)) {
					fail("reduced cost of x_%d is %v, c - A'y gives %v", j, d[j], dj)
				}
				bt := tol * (1 + math.Abs(x[j]))
				atLo := !math.IsInf(lo[j], -1) && math.Abs(x[j]-lo[j]) <= bt
				atUp := !math.IsInf(up[j], 1) && math.Abs(x[j]-up[j]) <= bt
				dt := 1e-6 * (1 + math.Abs(c[j]))
				switch {
				case atLo && atUp:
				case atLo:
					if sgn*d[j] < -dt {
						fail("x_%d at its lower bound with reduced cost %v", j, d[j])
					}
				case atUp:
					if sgn*d[j] > dt {
						fail("x_%d at its upper bound with reduced cost %v", j, d[j])
					}
				default:
					if math.Abs(d[j]) > dt {
						fail("x_%d = %v strictly inside [%v, %v] with reduced cost %v", j, x[j], lo[j], up[j], d[j])
					}
				}
				dualObj += d[j] * x[j] // x_j is at the active bound, or d_j = 0
			}
			if !near(dualObj, obj) {
				fail("primal objective %v, dual objective %v", obj, dualObj)
			}
		}
	}
	t.Logf("%d of %d LPs optimal", solved, trials)
	if solved < trials*9/10 {
		t.Fatalf("only %d of %d LPs optimal: the generator or the solver is off", solved, trials)
	}
}
