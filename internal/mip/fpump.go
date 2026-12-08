package mip

import (
	"math"
	"time"

	"gost/internal/simplex"
)

// feasibilityPump runs the objective feasibility pump (Fischetti, Glover
// and Lodi 2005; Achterberg and Berthold 2007) from the root LP solution,
// to find a first solution when the problem has none yet.
//
// Each round rounds the integer variables of the LP point x* to x~, then
// solves the LP that minimizes the distance to x~: for an integer variable
// rounded to its lower bound the cost is +1, to its upper bound -1 (general
// integers rounded strictly inside their bounds are not pulled), mixed with
// a fading share of the original objective (weight alpha, x0.9 each round).
// When x* is integral it is a solution (the LP keeps every row satisfied).
// When the rounding repeats, the variables whose LP value is farthest from
// their rounding are flipped (a short cycle) or a random-looking
// perturbation is applied (a longer one; a fixed linear congruential
// sequence keeps the run deterministic).
//
// The LP is the solver's own (root rows and cuts): only the costs change.
// The original costs, the basis and the LP solution are restored at the
// end. Effort: at most 50 rounds, an LP iteration budget of the root LP's
// iterations times 2 (at least 5 000), and 15 % of the time limit.
func (s *solver) feasibilityPump() bool {
	if s.hasIncumbent || len(s.intVars) == 0 || s.pricing() || s.lp.NumCols() != s.n {
		return false
	}
	t0 := time.Now()
	var deadline time.Time
	if s.opt.TimeLimit > 0 {
		deadline = t0.Add(s.opt.TimeLimit * 15 / 100)
	}
	saved := s.lp.GetBasis()
	savedCutoff := s.lp.ObjCutoff
	savedDeadline := s.lp.Deadline
	if !deadline.IsZero() && (savedDeadline.IsZero() || deadline.Before(savedDeadline)) {
		s.lp.Deadline = deadline // one pump LP may be long (satellites2-60-fs)
	}
	s.lp.ObjCutoff = math.Inf(1)
	budget := max(5000, 2*s.lp.TotalIter)
	iter0 := s.lp.TotalIter
	used := 0

	// Scale of the original objective relative to the distance function.
	cn := 0.0
	for j := 0; j < s.n; j++ {
		cn += s.p.Obj[j] * s.p.Obj[j]
	}
	cn = math.Sqrt(cn)
	objW := 0.0
	if cn > 0 {
		objW = math.Sqrt(float64(len(s.intVars))) / cn
	}
	alpha := 1.0

	x := append([]float64(nil), s.x...)
	xr := make([]float64, s.n)   // rounding x~
	prev := make([]float64, s.n) // previous rounding
	var hist []uint64
	seed := uint64(12345)
	rnd := func() float64 { // deterministic pseudo-random numbers in [0, 1)
		seed = seed*6364136223846793005 + 1442695040888963407
		return float64(seed>>11) / (1 << 53)
	}
	round := func() {
		for _, j := range s.intVars {
			v := math.Round(x[j])
			xr[j] = math.Max(s.lo0[j], math.Min(s.up0[j], v))
		}
	}
	hash := func() uint64 {
		h := uint64(14695981039346656037)
		for _, j := range s.intVars {
			h ^= uint64(int64(xr[j]))
			h *= 1099511628211
		}
		return h
	}
	found := false
	bestDist, bestX := math.Inf(1), []float64(nil) // closest LP point to its rounding
	round()
	for it := 0; it < 50 && used < budget; it++ {
		if !deadline.IsZero() && time.Now().After(deadline) || s.timeUp() {
			break
		}
		// Cycle handling.
		same := it > 0
		for _, j := range s.intVars {
			if xr[j] != prev[j] {
				same = false
				break
			}
		}
		if same {
			// flip the T variables farthest from their rounding
			type fv struct {
				j int
				d float64
			}
			var far []fv
			for _, j := range s.intVars {
				if d := math.Abs(x[j] - xr[j]); d > 0 {
					far = append(far, fv{j, d})
				}
			}
			T := 10 + int(rnd()*20)
			for k := 0; k < T && len(far) > 0; k++ {
				bi := 0
				for q := range far {
					if far[q].d > far[bi].d {
						bi = q
					}
				}
				j := far[bi].j
				if x[j] > xr[j] {
					xr[j] = math.Min(s.up0[j], xr[j]+1)
				} else {
					xr[j] = math.Max(s.lo0[j], xr[j]-1)
				}
				far[bi] = far[len(far)-1]
				far = far[:len(far)-1]
			}
		}
		h := hash()
		for _, old := range hist {
			if old == h {
				// longer cycle: perturb
				for _, j := range s.intVars {
					r := rnd() - 0.3
					if math.Abs(x[j]-xr[j])+math.Max(r, 0) > 0.5 {
						if xr[j] > s.lo0[j] && (xr[j] >= s.up0[j] || x[j] < xr[j]) {
							xr[j]--
						} else if xr[j] < s.up0[j] {
							xr[j]++
						}
					}
				}
				h = hash()
				break
			}
		}
		hist = append(hist, h)
		if len(hist) > 10 {
			hist = hist[1:]
		}
		copy(prev, xr)

		// Distance objective.
		for j := 0; j < s.n; j++ {
			c := alpha * objW * s.p.Obj[j]
			if s.isInt[j] {
				switch {
				case xr[j] <= s.lo0[j]:
					c += 1 - alpha
				case xr[j] >= s.up0[j]:
					c -= 1 - alpha
				}
			}
			s.lp.SetObjective(j, c)
		}
		alpha *= 0.9
		s.lp.MaxIter = budget - used
		st := s.lp.Solve()
		used += s.lp.Iter
		s.lp.MaxIter = 0
		if st != simplex.Optimal {
			break // includes the time limit of the pump (lp.Deadline)
		}
		s.lp.Primal(x)
		integral := true
		dist := 0.0
		for _, j := range s.intVars {
			if !isIntegral(x[j], s.opt.IntTol) {
				integral = false
			}
			dist += math.Abs(x[j] - math.Round(x[j]))
		}
		if dist < bestDist {
			bestDist, bestX = dist, append(bestX[:0], x...)
		}
		if integral {
			cand := append([]float64(nil), x...)
			for _, j := range s.intVars {
				cand[j] = math.Round(cand[j])
			}
			if s.newIncumbent(cand, s.objOf(cand), "fpump") {
				found = true
				break
			}
		}
		round()
	}
	// Restore the root LP.
	for j := 0; j < s.n; j++ {
		s.lp.SetObjective(j, s.p.Obj[j])
	}
	s.lp.SetBasis(saved)
	s.lp.Deadline = savedDeadline
	s.lp.ObjCutoff = savedCutoff
	if s.hasIncumbent {
		s.lp.ObjCutoff = s.cutoffValue()
	}
	s.lp.Solve()
	s.lp.Primal(s.x)
	// Count the pump's iterations in the statistics, but not in
	// lp.TotalIter, which sets the budgets of the dives and strong
	// branching.
	s.extraIters += s.lp.TotalIter - iter0
	s.lp.TotalIter = iter0
	if s.opt.heurDebug {
		println("fpump found", found, "iters", used, "dt", time.Since(t0).String())
	}
	// The pump often ends a few variables short of an integral point:
	// search the neighbourhood of its closest point (variables integral
	// there are fixed, the others limited to floor/ceil) with a small
	// sub-MIP, as RENS does around the LP solution.
	if !found && bestX != nil {
		found = s.rensAround(bestX, "FP-RENS", 0.5)
	}
	return found
}
