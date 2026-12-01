package simplex

import "math"

// Solution quality in the original (unscaled) units.
//
// The simplex works on the scaled problem with absolute tolerances; a tiny
// violation of a scaled bound or row can be a large one in the user's
// units when the scale factors are extreme, and a reduced cost below the
// scaled dual tolerance can hide a real loss of optimality. Before
// declaring optimality, Solve measures the solution in the original units:
//
//   - primal: violation of each bound relative to 1+|bound|, and of each
//     row (activity recomputed from x, not taken from the basic logical)
//     relative to 1 + max(|row bound|, max_j |a_ij x_j|);
//   - dual: reduced costs recomputed as c - A^T y, of the wrong sign for a
//     variable that is not at the corresponding bound, relative to
//     1 + max_j |c_j|;
//   - gap: the objective minus the Lagrangian lower bound given by the
//     duals y (min over the bounds of (c - A^T y) x + y^T r), relative to
//     1 + |objective|. This is scale-invariant and measures directly how far
//     from optimal the objective may be: a dual infeasibility on a variable
//     with a wide range counts, one on a variable with a tiny range does
//     not. Infinite bounds with a reduced cost of the wrong sign (within the
//     dual tolerance) contribute d_j x_j.
//
// When a measure exceeds its threshold, Solve refactors, tightens the
// scaled tolerances and resumes the simplex (at most three times); whatever
// remains is reported by Quality. (Removing the scaling as a last resort
// was tried: on badly scaled models it made matters worse.)

// Unscaled thresholds (relative measures, see above).
var (
	UnscaledPrimalTol = envFloatSimplex("GOST_UNSCALEDPTOL", 1e-7)
	UnscaledDualTol   = envFloatSimplex("GOST_UNSCALEDDTOL", 1e-7)
	GapTol            = envFloatSimplex("GOST_GAPTOL", 1e-9)
)

// Quality describes the accuracy of the last solution.
type Quality struct {
	PrimalInf float64 // largest relative primal violation (original units)
	DualInf   float64 // largest relative dual infeasibility (original units)
	Gap       float64 // relative gap between the objective and the dual bound
	Tightened int     // tolerance tightenings needed
}

// Quality returns the accuracy measures of the last Solve.
func (lp *LP) Quality() Quality { return lp.quality }

// Accurate tells whether the last solution meets the unscaled thresholds.
func (lp *LP) Accurate() bool {
	q := lp.quality
	return q.PrimalInf <= UnscaledPrimalTol && q.DualInf <= UnscaledDualTol && q.Gap <= GapTol
}

// measureQuality computes the unscaled primal and dual measures of the
// current solution. It also tells which of the scaled tolerances is too
// loose: the largest scaled violation of an offending entry.
func (lp *LP) measureQuality() (pinf, dinf, gap float64) {
	n, m := lp.n, lp.m
	sc := lp.sc
	// Primal: bounds of the structurals.
	for j := 0; j < n; j++ {
		x := lp.x[j] * sc[j]
		if l := lp.lb[j] * sc[j]; !math.IsInf(l, -1) && x < l {
			pinf = math.Max(pinf, (l-x)/(1+math.Abs(l)))
		}
		if u := lp.ub[j] * sc[j]; !math.IsInf(u, 1) && x > u {
			pinf = math.Max(pinf, (x-u)/(1+math.Abs(u)))
		}
	}
	// Rows: activities recomputed from the structurals (scaled units, then
	// both the violation and the reference magnitude scale by sc[n+i]).
	act := make([]float64, m)
	mag := make([]float64, m)
	for j := 0; j < n; j++ {
		xj := lp.x[j]
		if xj == 0 {
			continue
		}
		for p, i := range lp.colIdx[j] {
			t := lp.colVal[j][p] * xj
			act[i] += t
			mag[i] = math.Max(mag[i], math.Abs(t))
		}
	}
	for i := 0; i < m; i++ {
		s := sc[n+i]
		l, u := lp.lb[n+i], lp.ub[n+i]
		ref := mag[i]
		if !math.IsInf(l, -1) {
			ref = math.Max(ref, math.Abs(l))
		}
		if !math.IsInf(u, 1) {
			ref = math.Max(ref, math.Abs(u))
		}
		v := 0.0
		if act[i] < l {
			v = l - act[i]
		} else if act[i] > u {
			v = act[i] - u
		}
		if v > 0 {
			pinf = math.Max(pinf, v*s/(1+ref*s))
		}
	}
	// Dual: y_i = d_{n+i} (logical column -e_i), d_j = c_j - a_j^T y,
	// all in scaled units; original d_j = d_j / (sc_j * cscale).
	cmax := 0.0
	for j := 0; j < n; j++ {
		cmax = math.Max(cmax, math.Abs(lp.costOrig[j]/(sc[j]*lp.cscale)))
	}
	ref := 1 + cmax
	const ptol = 1e-9
	check := func(j int, d float64) {
		l, u, x := lp.lb[j], lp.ub[j], lp.x[j]
		if l == u {
			return
		}
		do := d / (sc[j] * lp.cscale)
		if do > 0 && x > l+ptol*(1+math.Abs(l)) {
			dinf = math.Max(dinf, do/ref)
		}
		if do < 0 && x < u-ptol*(1+math.Abs(u)) {
			dinf = math.Max(dinf, -do/ref)
		}
	}
	// Lagrangian bound, in scaled units (the gap is relative).
	obj, bound := 0.0, 0.0
	lagr := func(d, l, u, x float64) float64 {
		switch {
		case d > 0 && !math.IsInf(l, -1):
			return d * l
		case d < 0 && !math.IsInf(u, 1):
			return d * u
		}
		return d * x
	}
	for j := 0; j < n; j++ {
		d := lp.costOrig[j]
		for p, i := range lp.colIdx[j] {
			d -= lp.colVal[j][p] * lp.d[n+i]
		}
		check(j, d)
		obj += lp.costOrig[j] * lp.x[j]
		bound += lagr(d, lp.lb[j], lp.ub[j], lp.x[j])
	}
	for i := 0; i < m; i++ {
		bound += lagr(lp.d[n+i], lp.lb[n+i], lp.ub[n+i], act[i])
	}
	gap = math.Max(0, obj-bound) / (1 + math.Abs(obj))
	for i := 0; i < m; i++ {
		// The activity is the logical's value; use the recomputed one.
		l, u := lp.lb[n+i], lp.ub[n+i]
		if l == u {
			continue
		}
		d := lp.d[n+i] / (sc[n+i] * lp.cscale)
		x := act[i]
		if d > 0 && x > l+ptol*(1+math.Abs(l)) {
			dinf = math.Max(dinf, d/ref)
		}
		if d < 0 && x < u-ptol*(1+math.Abs(u)) {
			dinf = math.Max(dinf, -d/ref)
		}
	}
	return
}
