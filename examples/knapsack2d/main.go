// Two-dimensional 0-1 knapsack: choose the pick lists of a wave so as to
// maximize their total value within a time budget and a volume budget.
//
// Model, with P the candidate pick lists:
//
//	max  Σ_p C_p·x_p
//	s.t. Σ_p T_p·x_p ≤ Tmax        (picking time)
//	     Σ_p V_p·x_p ≤ Vmax        (volume: carts, packing, dock)
//	     x_p ∈ {0, 1}
//
// This is the multidimensional knapsack problem (MKP, also "d-dimensional"
// or "multi-constraint" knapsack) with d = 2. It is not the "multiple
// knapsack" problem, where there are several knapsacks and every item goes
// into at most one of them (that one would be: several waves or pickers,
// each with its own budgets, and x_pk ∈ {0, 1} with Σ_k x_pk ≤ 1).
//
// Properties used below:
//   - the LP relaxation has at most 2 fractional variables (a basic
//     solution has at most 2 basic structural columns besides the slacks
//     and the variables at a bound), so the LP bound is usually tight and
//     rounding it down gives a good solution;
//   - with integer weights, dynamic programming over (time, volume) solves
//     it exactly in O(n·Tmax·Vmax): pseudo-polynomial, fine for 2
//     dimensions and moderate budgets, hopeless beyond (the table grows as
//     the product of all the capacities). The MIP does not care about the
//     size of the numbers.
//
// The program builds a random instance with correlated values (value
// roughly proportional to the resources used, which is what makes
// knapsacks hard), then compares:
//
//  1. a greedy heuristic (decreasing value per unit of "scaled resource"
//     C_p / (T_p/Tmax + V_p/Vmax), then a pass to fill the remaining room);
//
//  2. the LP relaxation (upper bound, fractional variables, dual prices
//     of a minute and of a liter);
//
//  3. the GoST branch-and-cut, with the greedy solution as MIP start;
//
//  4. the exact dynamic program (independent check of the optimum).
//
//     go run ./examples/knapsack2d [n] [seed]
package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"sort"
	"strconv"
	"time"

	"gost"
)

func main() {
	n, seed := 60, int64(1)
	if len(os.Args) > 1 {
		n, _ = strconv.Atoi(os.Args[1])
	}
	if len(os.Args) > 2 {
		seed, _ = strconv.ParseInt(os.Args[2], 10, 64)
	}
	rng := rand.New(rand.NewSource(seed))

	// --- Instance -----------------------------------------------------------
	// T[p]: picking time (minutes), V[p]: volume (liters), C[p]: value
	// (e.g. orders due today, weighted by priority). Values are correlated
	// with the resources: about 1 point per minute and per 4 liters, ±20 %.
	T, V, C := make([]int, n), make([]int, n), make([]int, n)
	sumT, sumV := 0, 0
	for p := 0; p < n; p++ {
		T[p] = 3 + rng.Intn(38)   // 3..40 min
		V[p] = 10 + rng.Intn(141) // 10..150 l
		base := float64(T[p]) + float64(V[p])/4
		C[p] = int(math.Round(base * (0.8 + 0.4*rng.Float64())))
		sumT += T[p]
		sumV += V[p]
	}
	Tmax, Vmax := sumT/2, sumV/2 // budgets: half of what all the lists need
	fmt.Printf("%d pick lists, time budget %d of %d min, volume budget %d of %d l\n", n, Tmax, sumT, Vmax, sumV)

	// value and check of a selection.
	eval := func(sel []bool) (val, t, v int) {
		for p, s := range sel {
			if s {
				val, t, v = val+C[p], t+T[p], v+V[p]
			}
		}
		return
	}

	// --- 1. Greedy ----------------------------------------------------------
	// Lists by decreasing value per scaled resource; take a list whenever
	// it fits (so smaller lists further down still fill the room left).
	order := make([]int, n)
	for p := range order {
		order[p] = p
	}
	ratio := func(p int) float64 {
		return float64(C[p]) / (float64(T[p])/float64(Tmax) + float64(V[p])/float64(Vmax))
	}
	sort.SliceStable(order, func(a, b int) bool { return ratio(order[a]) > ratio(order[b]) })
	greedy := make([]bool, n)
	t, v := 0, 0
	for _, p := range order {
		if t+T[p] <= Tmax && v+V[p] <= Vmax {
			greedy[p] = true
			t, v = t+T[p], v+V[p]
		}
	}
	gVal, gT, gV := eval(greedy)
	fmt.Printf("\ngreedy:      value %d (time %d, volume %d)\n", gVal, gT, gV)

	// --- Model --------------------------------------------------------------
	m := gost.NewModel("knapsack2d")
	x := make([]gost.Var, n)
	obj, time_, vol := gost.NewExpr(), gost.NewExpr(), gost.NewExpr()
	for p := 0; p < n; p++ {
		x[p] = m.AddVar(0, 1, 0, gost.Binary, fmt.Sprintf("x_%d", p))
		obj.Add(float64(C[p]), x[p])
		time_.Add(float64(T[p]), x[p])
		vol.Add(float64(V[p]), x[p])
	}
	m.SetObjective(obj, gost.Maximize)
	cT := m.AddConstr(time_, gost.LessEq, float64(Tmax), "time")
	cV := m.AddConstr(vol, gost.LessEq, float64(Vmax), "volume")

	// The model as GoST sees it: sizes, coefficient ranges, and (for small
	// instances) the model itself in the LP format.
	fmt.Print("\n", m.Summary())
	if n <= 60 {
		fmt.Print("\n", m.String(), "\n")
	}

	// --- 2. LP relaxation -----------------------------------------------------
	// The same model with continuous variables: a pure LP, so the solution
	// comes with duals. The dual of "time" is the value of one more minute
	// of picking, the dual of "volume" the value of one more liter; the
	// reduced cost of x_p is C_p minus what its time and volume are worth
	// at these prices (x_p = 1 when > 0, 0 when < 0, fractional when 0).
	for p := 0; p < n; p++ {
		m.SetVarType(x[p], gost.Continuous)
	}
	lp, err := m.Solve(gost.DefaultParams())
	if err != nil {
		panic(err)
	}
	var frac []string
	for p := 0; p < n; p++ {
		if f := lp.Value(x[p]); f > 1e-6 && f < 1-1e-6 {
			frac = append(frac, fmt.Sprintf("x_%d = %.3f", p, f))
		}
	}
	fmt.Printf("LP bound:    %.2f (%d fractional variables: %v)\n", lp.Objective, len(frac), frac)
	fmt.Printf("             a minute is worth %.3f, a liter %.3f\n\n", lp.Dual(cT), lp.Dual(cV))
	m.WriteReport(os.Stdout, lp, gost.ReportOptions{MaxLines: 8})
	fmt.Println()
	for p := 0; p < n; p++ {
		m.SetVarType(x[p], gost.Binary)
	}

	// --- 3. Branch-and-cut, greedy solution as MIP start -----------------------
	for p := 0; p < n; p++ {
		m.SetStart(x[p], map[bool]float64{true: 1, false: 0}[greedy[p]])
	}
	prm := gost.DefaultParams()
	prm.TimeLimit = 60 * time.Second
	res, err := m.Solve(prm)
	if err != nil {
		panic(err)
	}
	mip := make([]bool, n)
	for p := 0; p < n; p++ {
		mip[p] = res.Value(x[p]) > 0.5
	}
	mVal, mT, mV := eval(mip)
	fmt.Printf("GoST MIP:    value %d (time %d, volume %d), %s, root bound %.2f, %d nodes, %d cuts, %v\n",
		mVal, mT, mV, res.Status, res.RootBound, res.Nodes, res.Cuts, res.Time.Round(time.Millisecond))
	if mT > Tmax || mV > Vmax || math.Abs(float64(mVal)-res.Objective) > 1e-6 {
		fmt.Println("ERROR: the MIP solution is infeasible or its value is wrong")
	}
	fmt.Println()
	fmt.Print(m.Report(res))
	fmt.Println()

	// --- 4. Exact dynamic program over (time, volume) ------------------------------
	// f[t][v] = best value with time ≤ t and volume ≤ v using the lists seen
	// so far; lists are added one by one, the table being scanned from the
	// top so that each list is used at most once (as in the 1-D 0-1
	// knapsack). take[p] records, for every cell, whether list p improved
	// it, to rebuild the selection backwards.
	cells := (Tmax + 1) * (Vmax + 1)
	if cells > 50_000_000 {
		fmt.Printf("DP skipped (%d cells)\n", cells)
		return
	}
	t0 := time.Now()
	W := Vmax + 1
	f := make([]int32, cells)
	take := make([][]uint64, n) // bitsets over the cells
	for p := 0; p < n; p++ {
		take[p] = make([]uint64, (cells+63)/64)
		for tt := Tmax; tt >= T[p]; tt-- {
			for vv := Vmax; vv >= V[p]; vv-- {
				c := tt*W + vv
				if cand := f[c-T[p]*W-V[p]] + int32(C[p]); cand > f[c] {
					f[c] = cand
					take[p][c/64] |= 1 << (c % 64)
				}
			}
		}
	}
	dp := make([]bool, n)
	tt, vv := Tmax, Vmax
	for p := n - 1; p >= 0; p-- {
		if c := tt*W + vv; take[p][c/64]>>(c%64)&1 == 1 {
			dp[p] = true
			tt, vv = tt-T[p], vv-V[p]
		}
	}
	dVal, dT, dV := eval(dp)
	fmt.Printf("DP (exact):  value %d (time %d, volume %d), %d cells, %v\n", dVal, dT, dV, cells, time.Since(t0).Round(time.Millisecond))
	switch {
	case int(f[cells-1]) != dVal:
		fmt.Println("ERROR: DP rebuild inconsistent")
	case res.Status == gost.StatusOptimal && dVal != mVal:
		fmt.Println("ERROR: MIP and DP optima differ")
	default:
		fmt.Printf("\noptimum %d: greedy %.2f %% below, LP bound %.2f %% above\n",
			dVal, 100*float64(dVal-gVal)/float64(dVal), 100*(lp.Objective-float64(dVal))/float64(dVal))
	}
}
