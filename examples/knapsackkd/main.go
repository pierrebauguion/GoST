// k-dimensional 0-1 knapsack (multidimensional knapsack problem, MKP):
//
//	max  Σ_j p_j·x_j
//	s.t. Σ_j w_ij·x_j ≤ b_i      i = 1..k   (k resources)
//	     x_j ∈ {0, 1}            j = 1..n
//
// examples/knapsack2d is the case k = 2 with a warehouse reading (time and
// volume of pick lists) and an exact check by dynamic programming over
// (time, volume). That check does not scale with k: its table has
// Π_i (b_i + 1) cells. Here the instances follow the generator of the
// OR-Library MKP benchmark (Chu & Beasley 1998):
//
//	w_ij ~ U{0..1000}, b_i = α·Σ_j w_ij (tightness α, default 0.5),
//	p_j = Σ_i w_ij / k + 500·q_j, q_j ~ U(0, 1)   (profits correlated
//	with the weights, the hard case)
//
// and the program compares:
//  1. the LP relaxation: upper bound, at most k fractional variables, and
//     dual prices λ_i of the k resources;
//  2. a greedy heuristic on the surrogate constraint Σ_i λ_i·(row i):
//     items by decreasing p_j / Σ_i λ_i w_ij, taken when they fit in all
//     k rows, then a pass adding any item that still fits (Pirkul 1987);
//  3. the GoST branch-and-cut, with the greedy solution as MIP start;
//  4. an independent exact check for small n: a depth-first
//     branch-and-bound written here, bounded by the Dantzig bound of the
//     surrogate knapsack (the fractional knapsack on Σ_i λ_i·(row i) is a
//     relaxation of the k rows since λ ≥ 0).
//
// With "sweep", it solves instances for k = 1, 2, 5, 10, 30 at fixed n and
// shows how the LP gap and the tree grow with the number of resources.
//
//	go run ./examples/knapsackkd [n] [k] [seed] [alpha]   (default 50 5 1 0.5)
//	go run ./examples/knapsackkd sweep [n] [seed]          (default 50 1)
//
// References: P. C. Chu, J. E. Beasley, A genetic algorithm for the
// multidimensional knapsack problem, Journal of Heuristics 4 (1998);
// H. Pirkul, A heuristic solution procedure for the multiconstraint
// zero-one knapsack problem, Naval Research Logistics 34 (1987);
// A. Fréville, The multidimensional 0-1 knapsack problem: an overview,
// EJOR 155 (2004).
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

// instance is an MKP instance.
type instance struct {
	n, k int
	p    []float64   // profits
	w    [][]float64 // w[i][j]: use of resource i by item j
	b    []float64   // capacities
}

// generate builds a Chu–Beasley instance.
func generate(n, k int, seed int64, alpha float64) *instance {
	rng := rand.New(rand.NewSource(seed))
	in := &instance{n: n, k: k, p: make([]float64, n), w: make([][]float64, k), b: make([]float64, k)}
	for i := range in.w {
		in.w[i] = make([]float64, n)
		for j := range in.w[i] {
			in.w[i][j] = float64(rng.Intn(1001))
			in.b[i] += in.w[i][j]
		}
		in.b[i] = math.Floor(alpha * in.b[i])
	}
	for j := 0; j < n; j++ {
		s := 0.0
		for i := 0; i < k; i++ {
			s += in.w[i][j]
		}
		in.p[j] = math.Round(s/float64(k) + 500*rng.Float64())
	}
	return in
}

// eval returns the profit of x and whether it fits.
func (in *instance) eval(x []bool) (float64, bool) {
	val := 0.0
	use := make([]float64, in.k)
	for j, s := range x {
		if s {
			val += in.p[j]
			for i := range use {
				use[i] += in.w[i][j]
			}
		}
	}
	for i := range use {
		if use[i] > in.b[i]+1e-9 {
			return val, false
		}
	}
	return val, true
}

// model builds the GoST model (binary or relaxed).
func (in *instance) model(typ gost.VarType) (*gost.Model, []gost.Var, []gost.Constr) {
	m := gost.NewModel(fmt.Sprintf("mkp_%d_%d", in.n, in.k))
	x := make([]gost.Var, in.n)
	obj := gost.NewExpr()
	for j := range x {
		x[j] = m.AddVar(0, 1, 0, typ, fmt.Sprintf("x_%d", j))
		obj.Add(in.p[j], x[j])
	}
	m.SetObjective(obj, gost.Maximize)
	rows := make([]gost.Constr, in.k)
	for i := range rows {
		e := gost.NewExpr()
		for j := range x {
			if in.w[i][j] != 0 {
				e.Add(in.w[i][j], x[j])
			}
		}
		rows[i] = m.AddConstr(e, gost.LessEq, in.b[i], fmt.Sprintf("res_%d", i))
	}
	return m, x, rows
}

// surrogate returns the surrogate weights s_j = Σ_i λ_i w_ij, the surrogate
// capacity Σ_i λ_i b_i, and the items by decreasing p_j / s_j.
func (in *instance) surrogate(lambda []float64) ([]float64, float64, []int) {
	s := make([]float64, in.n)
	cap := 0.0
	for i, l := range lambda {
		cap += l * in.b[i]
		for j := range s {
			s[j] += l * in.w[i][j]
		}
	}
	order := make([]int, in.n)
	for j := range order {
		order[j] = j
	}
	ratio := func(j int) float64 {
		if s[j] <= 1e-12 {
			return math.Inf(1) // uses no priced resource
		}
		return in.p[j] / s[j]
	}
	sort.SliceStable(order, func(a, b int) bool { return ratio(order[a]) > ratio(order[b]) })
	return s, cap, order
}

// greedy fills the knapsack in the given order, then adds any item that
// still fits.
func (in *instance) greedy(order []int) []bool {
	x := make([]bool, in.n)
	use := make([]float64, in.k)
	fits := func(j int) bool {
		for i := range use {
			if use[i]+in.w[i][j] > in.b[i] {
				return false
			}
		}
		return true
	}
	for pass := 0; pass < 2; pass++ {
		for _, j := range order {
			if !x[j] && fits(j) {
				x[j] = true
				for i := range use {
					use[i] += in.w[i][j]
				}
			}
		}
	}
	return x
}

// exactBB is a depth-first branch-and-bound independent of GoST. Items are
// taken in surrogate order; at each node the bound is the current profit
// plus the Dantzig bound of the remaining items on the remaining surrogate
// capacity; feasibility is checked on the k rows. start is the best known
// value (pruning uses > start + 1e-9, so a solution of value start is not
// re-found; if none better exists, start is optimal). Returns the best
// value, its selection (nil if start was not improved), the nodes and
// whether the search finished within maxNodes.
func (in *instance) exactBB(lambda []float64, start float64, maxNodes int) (float64, []bool, int, bool) {
	s, scap, order := in.surrogate(lambda)
	n := in.n
	best, nodes := start, 0
	var bestX []bool
	x := make([]bool, n)
	use := make([]float64, in.k)
	// dantzig: bound of items order[d:] on surrogate capacity c.
	dantzig := func(d int, c float64) float64 {
		b := 0.0
		for _, j := range order[d:] {
			if s[j] <= c {
				b += in.p[j]
				c -= s[j]
			} else {
				return b + in.p[j]*c/s[j]
			}
		}
		return b
	}
	var dfs func(d int, val, c float64) bool
	dfs = func(d int, val, c float64) bool {
		nodes++
		if nodes > maxNodes {
			return false
		}
		if val > best+1e-9 {
			best = val
			bestX = append([]bool(nil), x...)
		}
		if d == n || val+dantzig(d, c) <= best+1e-9 {
			return true
		}
		j := order[d]
		fits := s[j] <= c+1e-9
		for i := range use {
			if use[i]+in.w[i][j] > in.b[i] {
				fits = false
			}
		}
		if fits { // take item j first
			x[j] = true
			for i := range use {
				use[i] += in.w[i][j]
			}
			ok := dfs(d+1, val+in.p[j], c-s[j])
			x[j] = false
			for i := range use {
				use[i] -= in.w[i][j]
			}
			if !ok {
				return false
			}
		}
		return dfs(d+1, val, c)
	}
	done := dfs(0, 0, scap)
	return best, bestX, nodes, done
}

// run solves one instance; verbose prints the details.
func run(in *instance, verbose bool) (lp, greedy, opt float64, nodes int, st gost.Status, dt time.Duration) {
	// --- 1. LP relaxation (pure LP: duals available) ----------------------
	mr, xr, rows := in.model(gost.Continuous)
	lpRes, err := mr.Solve(gost.DefaultParams())
	if err != nil {
		panic(err)
	}
	lambda := make([]float64, in.k)
	nfrac := 0
	for i, r := range rows {
		lambda[i] = math.Max(0, lpRes.Dual(r)) // ≥ 0 up to rounding
	}
	for _, v := range xr {
		if f := lpRes.Value(v); f > 1e-6 && f < 1-1e-6 {
			nfrac++
		}
	}

	// --- 2. Surrogate greedy -------------------------------------------------
	_, _, order := in.surrogate(lambda)
	gx := in.greedy(order)
	gVal, ok := in.eval(gx)
	if !ok {
		panic("greedy solution infeasible")
	}

	// --- 3. Branch-and-cut with the greedy solution as MIP start ----------------
	m, x, _ := in.model(gost.Binary)
	for j := range x {
		v := 0.0
		if gx[j] {
			v = 1
		}
		m.SetStart(x[j], v)
	}
	prm := gost.DefaultParams()
	prm.TimeLimit = 60 * time.Second
	prm.RelGap = 1e-12 // prove optimality exactly (default 1e-4: stop at a 0.01 % gap; 0 means default)
	res, err := m.Solve(prm)
	if err != nil {
		panic(err)
	}
	mx := make([]bool, in.n)
	for j := range x {
		mx[j] = res.Value(x[j]) > 0.5
	}
	mVal, ok := in.eval(mx)
	if !ok || math.Abs(mVal-res.Objective) > 1e-6 {
		fmt.Println("ERROR: the MIP solution is infeasible or its value is wrong")
	}

	if verbose {
		fmt.Print(m.Summary())
		if in.n*in.k <= 60 {
			fmt.Print("\n", m.String())
		}
		fmt.Printf("\nLP bound:  %.2f (%d fractional variables, at most k = %d)\n", lpRes.Objective, nfrac, in.k)
		fmt.Print("           dual prices of the resources:")
		for i, l := range lambda {
			fmt.Printf(" res_%d %.4g", i, l)
		}
		fmt.Printf("\ngreedy:    %.0f (surrogate order p_j / Σ_i λ_i w_ij)\n", gVal)
		fmt.Printf("GoST MIP:  %.0f, %s, root bound %.2f, %d nodes, %d cuts, %v\n\n",
			res.Objective, res.Status, res.RootBound, res.Nodes, res.Cuts, res.Time.Round(time.Millisecond))
		m.WriteReport(os.Stdout, res, gost.ReportOptions{MaxLines: 12})

		// --- 4. Independent exact check --------------------------------------------
		if res.Status == gost.StatusOptimal {
			t0 := time.Now()
			// Is there anything better than the MIP optimum? (If yes, GoST is wrong.)
			best, bx, bn, done := in.exactBB(lambda, res.Objective-1, 50_000_000)
			switch {
			case !done:
				fmt.Printf("\nexact check: stopped after %d nodes (instance too large for the simple B&B)\n", bn)
			case bx == nil || math.Abs(best-res.Objective) > 1e-6:
				fmt.Printf("\nERROR: exact check finds %.0f, GoST %.0f\n", best, res.Objective)
			default:
				fmt.Printf("\nexact check (surrogate B&B, %d nodes, %v): optimum %.0f confirmed\n",
					bn, time.Since(t0).Round(time.Millisecond), best)
			}
		}
	}
	return lpRes.Objective, gVal, res.Objective, res.Nodes, res.Status, res.Time
}

func main() {
	if len(os.Args) > 1 && os.Args[1] == "sweep" {
		n, seed := 50, int64(1)
		if len(os.Args) > 2 {
			n, _ = strconv.Atoi(os.Args[2])
		}
		if len(os.Args) > 3 {
			seed, _ = strconv.ParseInt(os.Args[3], 10, 64)
		}
		fmt.Printf("n = %d, alpha = 0.5, seed %d\n\n", n, seed)
		fmt.Printf("%4s %10s %10s %10s %9s %9s %8s %10s  %s\n", "k", "LP bound", "greedy", "optimum", "greedy%", "LP gap%", "nodes", "time", "status")
		for _, k := range []int{1, 2, 5, 10, 30} {
			in := generate(n, k, seed, 0.5)
			lp, g, opt, nodes, st, dt := run(in, false)
			fmt.Printf("%4d %10.1f %10.0f %10.0f %9.2f %9.2f %8d %10v  %s\n", k, lp, g, opt,
				100*(opt-g)/opt, 100*(lp-opt)/opt, nodes, dt.Round(time.Millisecond), st)
		}
		return
	}
	n, k, seed, alpha := 50, 5, int64(1), 0.5
	args := os.Args[1:]
	if len(args) > 0 {
		n, _ = strconv.Atoi(args[0])
	}
	if len(args) > 1 {
		k, _ = strconv.Atoi(args[1])
	}
	if len(args) > 2 {
		seed, _ = strconv.ParseInt(args[2], 10, 64)
	}
	if len(args) > 3 {
		alpha, _ = strconv.ParseFloat(args[3], 64)
	}
	fmt.Printf("MKP (Chu–Beasley generator): n = %d items, k = %d resources, tightness %.2f, seed %d\n\n", n, k, alpha, seed)
	run(generate(n, k, seed, alpha), true)
}
