// Bin assignment for products: choose which products p to process (x^p)
// and how many bins each one gets (y^p), within a processing throughput
// F^max and a total bin volume V^max.
//
// Model as written ("full", argument full):
//
//	max  Σ_p ( C_x^p·x^p + C_y^p·y^p + Σ_{i∈I} S_i^p·z_i^p )
//	s.t. Σ_p F^p·x^p ≤ F^max              (throughput)
//	     Σ_p V^bin·y^p ≤ V^max            (volume)
//	     Σ_{i∈I} i·z_i^p = y^p            for every p
//	     Σ_{i∈I} z_i^p = 1                for every p
//	     y^p ≥ x^p                        for every p
//	     x^p ∈ {0,1}, z_i^p ∈ {0,1}, y^p ∈ ℕ,   I = {0, 1, …, K}
//
// F^p is the throughput product p uses when it is processed, V^bin the
// volume of one bin, y^p the number of bins of p. C_x^p > 0 is the value of
// processing p, C_y^p < 0 the cost of one bin, S_i^p ≤ 0 the configuration
// score of i bins (S_0^p = 0). The binaries z_i^p select the number of bins
// ("one-hot" encoding), so S_i^p can be any function of it.
//
// Simplified model (default): three exact reductions remove y and x.
//
//  1. y^p = Σ_i i·z_i^p, so C_y^p·y^p = Σ_i i·C_y^p·z_i^p: the bin cost
//     moves into the score, S̃_i^p = S_i^p + i·C_y^p, and the volume row
//     becomes Σ_p Σ_i i·V^bin·z_i^p ≤ V^max. y^p is then only a name for
//     Σ_i i·z_i^p and disappears.
//  2. y^p ≥ x^p, i.e. Σ_i i·z_i^p ≥ x^p, is x^p ≤ 1 - z_0^p (one-hot z):
//     a processed product has at least one bin.
//  3. S̃_i^p < 0 for i ≥ 1 (C_y^p < 0, S_i^p ≤ 0): a product with bins but
//     not processed is strictly improved by taking z_0^p = 1 (better value,
//     less volume), so at the optimum x^p = 1 - z_0^p = Σ_{i≥1} z_i^p. x^p
//     and z_0^p disappear too.
//
// What is left is a two-constraint multiple-choice knapsack: each product
// takes at most one option i ∈ {1, …, K} ("processed with i bins"), of
// value v_i^p = C_x^p + i·C_y^p + S_i^p, throughput F^p and volume i·V^bin:
//
//	max  Σ_p Σ_{i=1..K} v_i^p·w_i^p
//	s.t. Σ_p F^p·Σ_i w_i^p ≤ F^max
//	     Σ_p Σ_i i·V^bin·w_i^p ≤ V^max
//	     Σ_i w_i^p ≤ 1                    for every p
//	     w_i^p ∈ {0,1}
//
// K binaries and one row per product instead of K + 3 variables and three
// rows. x^p = Σ_i w_i^p, y^p = Σ_i i·w_i^p.
//
// Data (random, fixed seed): n products; F^p = 5 to 40 throughput units,
// D^p = 5 to 150 l, V^bin = 40 l, K = 4 bins at most per product,
// C_x^p = 10 to 40, C_y^p = -1 to -5, S_i^p = -round(b^p·g(D^p / (i·V^bin)))
// with b^p = 5 to 30, fill ratio r and g(r) = 2·(r - 1) if r > 1 (overflow),
// 1 - r otherwise (wasted space); F^max and V^max = half of what processing
// every product with the bins it needs would take.
//
// The program solves the chosen model with GoST, prints the model summary
// (and the model itself in the LP format for small n), the chosen
// products, then checks the optimum independently by dynamic programming
// over (throughput used, bins used): the products are taken one by one and
// each can be left out or processed with 1 to K bins, the two capacities
// being the only coupling between products. With "full", the dynamic
// program also allows bins without processing, as the full model does.
//
//	go run ./examples/assignment [n] [seed] [full]     (default 40 1)
package main

import (
	"fmt"
	"math"
	"math/rand"
	"os"
	"strconv"
	"time"

	"gost"
)

const (
	K    = 4    // at most K bins per product
	Vbin = 40.0 // liters per bin
)

func main() {
	n, seed := 40, int64(1)
	full := len(os.Args) > 3 && os.Args[3] == "full"
	if len(os.Args) > 1 {
		n, _ = strconv.Atoi(os.Args[1])
	}
	if len(os.Args) > 2 {
		seed, _ = strconv.ParseInt(os.Args[2], 10, 64)
	}
	rng := rand.New(rand.NewSource(seed))

	// --- Data -----------------------------------------------------------------
	F := make([]int, n)       // throughput used when processed
	D := make([]float64, n)   // volume of the product, liters
	Cx := make([]float64, n)  // value of processing the product (> 0)
	Cy := make([]float64, n)  // cost of one bin (< 0)
	S := make([][]float64, n) // S[p][i]: configuration score of i bins (≤ 0)
	sumF, sumBins := 0, 0
	for p := 0; p < n; p++ {
		F[p] = 5 + rng.Intn(36)
		D[p] = float64(5 + rng.Intn(146))
		need := int(math.Ceil(D[p] / Vbin)) // bins the product needs (1 to 4)
		Cx[p] = float64(10 + rng.Intn(31))
		Cy[p] = -float64(1 + rng.Intn(5))
		b := float64(5 + rng.Intn(26)) // scale of the penalty
		S[p] = make([]float64, K+1)    // S[p][0] = 0: no bin, no configuration
		for i := 1; i <= K; i++ {
			r := D[p] / (float64(i) * Vbin) // fill ratio of the i bins (> 1: overflow)
			g := 1 - r                      // wasted space
			if r > 1 {
				g = 2 * (r - 1) // overflow, twice as bad
			}
			S[p][i] = 0 - math.Round(b*g) // 0 - x, not -x: no "-0" in the output
		}
		sumF += F[p]
		sumBins += need
	}
	Fmax := sumF / 2
	Vmax := float64(sumBins/2) * Vbin
	model := "simplified (multiple-choice knapsack)"
	if full {
		model = "full (as written, with x, y, z)"
	}
	fmt.Printf("%d products, F^max = %d (of %d), V^max = %.0f l = %d bins of %.0f l (the products need %d)\nmodel: %s\n\n",
		n, Fmax, sumF, Vmax, int(Vmax/Vbin), Vbin, sumBins, model)

	// --- Model ------------------------------------------------------------------
	// Both versions end with bins(p) returning (x^p, y^p) from the solution.
	m := gost.NewModel("assignment")
	obj := gost.NewExpr()
	capF, capV := gost.NewExpr(), gost.NewExpr()
	var bins func(r *gost.Result, p int) (int, int)
	if full {
		x := make([]gost.Var, n)
		y := make([]gost.Var, n)
		z := make([][]gost.Var, n)
		for p := 0; p < n; p++ {
			x[p] = m.AddVar(0, 1, 0, gost.Binary, fmt.Sprintf("x_%d", p))
			y[p] = m.AddVar(0, K, 0, gost.Integer, fmt.Sprintf("y_%d", p))
			obj.Add(Cx[p], x[p]).Add(Cy[p], y[p])
			capF.Add(float64(F[p]), x[p])
			capV.Add(Vbin, y[p])
			link := gost.NewExpr().Add(-1, y[p]) // Σ i z_i - y = 0
			one := gost.NewExpr()                // Σ z_i = 1
			z[p] = make([]gost.Var, K+1)
			for i := 0; i <= K; i++ {
				z[p][i] = m.AddVar(0, 1, 0, gost.Binary, fmt.Sprintf("z_%d_%d", p, i))
				obj.Add(S[p][i], z[p][i])
				if i > 0 {
					link.Add(float64(i), z[p][i])
				}
				one.Add(1, z[p][i])
			}
			m.AddConstr(link, gost.Equal, 0, fmt.Sprintf("bins_%d", p))
			m.AddConstr(one, gost.Equal, 1, fmt.Sprintf("onehot_%d", p))
			m.AddConstr(gost.NewExpr().Add(1, y[p]).Add(-1, x[p]), gost.GreaterEq, 0, fmt.Sprintf("atleast1_%d", p))
		}
		bins = func(r *gost.Result, p int) (int, int) {
			xp := int(math.Round(r.Value(x[p])))
			yp := int(math.Round(r.Value(y[p])))
			for i := 0; i <= K; i++ {
				if r.Value(z[p][i]) > 0.5 && i != yp {
					fmt.Printf("ERROR: product %d: y %d but z selects %d\n", p, yp, i)
				}
			}
			return xp, yp
		}
	} else {
		w := make([][]gost.Var, n) // w[p][i-1]: p processed with i bins
		for p := 0; p < n; p++ {
			one := gost.NewExpr() // Σ_i w_i ≤ 1
			w[p] = make([]gost.Var, K)
			for i := 1; i <= K; i++ {
				v := m.AddVar(0, 1, 0, gost.Binary, fmt.Sprintf("w_%d_%d", p, i))
				w[p][i-1] = v
				obj.Add(Cx[p]+float64(i)*Cy[p]+S[p][i], v)
				capF.Add(float64(F[p]), v)
				capV.Add(float64(i)*Vbin, v)
				one.Add(1, v)
			}
			m.AddConstr(one, gost.LessEq, 1, fmt.Sprintf("choice_%d", p))
		}
		bins = func(r *gost.Result, p int) (int, int) {
			for i := 1; i <= K; i++ {
				if r.Value(w[p][i-1]) > 0.5 {
					return 1, i
				}
			}
			return 0, 0
		}
	}
	fmt.Print("\n", m.Summary())
	if n <= 60 {
		fmt.Print("\n", m.String(), "\n")
	}
	m.SetObjective(obj, gost.Maximize)
	m.AddConstr(capF, gost.LessEq, float64(Fmax), "throughput")
	m.AddConstr(capV, gost.LessEq, Vmax, "volume")

	fmt.Print(m.Summary())
	if n <= 4 {
		fmt.Print("\n", m.String())
	}

	// --- Solve ----------------------------------------------------------------
	prm := gost.DefaultParams()
	prm.RelGap = 1e-12 // prove the optimum exactly (0 would mean the default 1e-4)
	prm.TimeLimit = 60 * time.Second
	res, err := m.Solve(prm)
	if err != nil {
		panic(err)
	}
	// +0 below: a maximization optimum of 0 would print as "-0".
	fmt.Printf("\nGoST: %s, value %.0f, root bound %.2f, %d nodes, %d cuts, %v\n",
		res.Status, res.Objective+0, res.RootBound+0, res.Nodes, res.Cuts, res.Time.Round(time.Millisecond))

	// Chosen products, and an independent check of the solution: its value
	// is recomputed with the original model (C_x, C_y and S separately).
	val, usedF, usedBins := 0.0, 0, 0
	fmt.Println("\nproduct  throughput  liters  bins  score  value")
	for p := 0; p < n; p++ {
		xp, yp := bins(res, p)
		if yp < xp {
			fmt.Printf("ERROR: product %d processed without a bin\n", p)
		}
		v := float64(xp)*Cx[p] + float64(yp)*Cy[p] + S[p][yp]
		val += v
		usedF += xp * F[p]
		usedBins += yp
		if xp == 1 || yp > 0 {
			fmt.Printf("%7d  %10d  %6.0f  %4d  %5.0f  %5.0f%s\n", p, F[p], D[p], yp, S[p][yp], v, map[bool]string{true: "", false: "  (bins only)"}[xp == 1])
		}
	}
	fmt.Printf("total: value %.0f, throughput %d of %d, %d of %d bins\n", val, usedF, Fmax, usedBins, int(Vmax/Vbin))
	if usedF > Fmax || float64(usedBins)*Vbin > Vmax+1e-9 || math.Abs(val-res.Objective) > 1e-6 {
		fmt.Println("ERROR: the solution violates a capacity or its value is wrong")
	}

	// --- Exact check: dynamic programming over (throughput, bins) ------------
	// best[f][b] = best value of the products seen so far using at most
	// f throughput and b bins. A product can be: not processed with no bin
	// (value 0) or, with "full" only, with 1..K bins (x = 0, y = i: value
	// C_y·i + S_i), or processed with 1..K bins (x = 1: value
	// C_x + C_y·i + S_i, F^p throughput). The DP works on the original data,
	// not on the reduced values v_i^p, so it also checks the reduction.
	B := int(Vmax / Vbin)
	best := make([][]float64, Fmax+1)
	for f := range best {
		best[f] = make([]float64, B+1)
	}
	next := make([][]float64, Fmax+1)
	for f := range next {
		next[f] = make([]float64, B+1)
	}
	for p := 0; p < n; p++ {
		for f := 0; f <= Fmax; f++ {
			for b := 0; b <= B; b++ {
				v := math.Inf(-1)
				for i := 0; i <= K && i <= b; i++ {
					base := Cy[p]*float64(i) + S[p][i]
					if i == 0 || full {
						v = math.Max(v, best[f][b-i]+base) // x = 0
					}
					if i >= 1 && f >= F[p] {
						v = math.Max(v, best[f-F[p]][b-i]+base+Cx[p]) // x = 1
					}
				}
				next[f][b] = v
			}
		}
		best, next = next, best
	}
	dp := best[Fmax][B]
	fmt.Printf("\ndynamic programming: optimum %.0f", dp)
	if res.Status == gost.StatusOptimal && math.Abs(dp-res.Objective) > 1e-6 {
		fmt.Println("  ERROR: differs from GoST")
	} else {
		fmt.Println("  (same as GoST)")
	}
}
