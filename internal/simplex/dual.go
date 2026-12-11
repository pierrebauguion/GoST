package simplex

import (
	"gost/internal/lu"
	"math"
	"sort"
	"time"
)

// tinyPivot: smallest |alpha| considered by the ratio test when an
// infeasibility claim has to be checked.
var tinyPivot = envFloatSimplex("GOST_TINYPIVOT", 1e-11)

// maxTinyMove: a variable with a tiny pivot and an infinite range is not
// considered able to repair an infeasibility that would need a larger move
// (scaled units).
var maxTinyMove = envFloatSimplex("GOST_MAXTINYMOVE", 1e9)

type ratioCand struct {
	j     int
	ratio float64
	abs   float64 // |alpha_j|
}

// sortRatio sorts candidates by increasing ratio.
func sortRatio(c []ratioCand) {
	sort.Slice(c, func(a, b int) bool { return c[a].ratio < c[b].ratio })
}

// selectRatio reorders c so that c[:k] holds k smallest ratios (in any
// order) and c[k:] the others (Hoare quickselect, median-of-three pivot;
// 0 < k < len(c)).
func selectRatio(c []ratioCand, k int) {
	lo, hi := 0, len(c)-1
	for hi > lo {
		mid := lo + (hi-lo)/2
		a, b, d := c[lo].ratio, c[mid].ratio, c[hi].ratio
		piv := b
		if (a <= b) == (b <= d) {
			piv = b
		} else if (b <= a) == (a <= d) {
			piv = a
		} else {
			piv = d
		}
		i, j := lo, hi
		for i <= j {
			for c[i].ratio < piv {
				i++
			}
			for c[j].ratio > piv {
				j--
			}
			if i <= j {
				c[i], c[j] = c[j], c[i]
				i++
				j--
			}
		}
		// c[lo..j] ≤ piv ≤ c[i..hi]
		switch {
		case k <= j:
			hi = j
		case k >= i:
			lo = i
		default:
			return
		}
	}
}

// dualSimplex runs the bounded dual simplex from a dual feasible basis.
// It returns Optimal (primal feasible), Infeasible, Cutoff, IterLimit,
// TimeLimit, Numerical, or Unknown when dual feasibility is lost and the
// caller should switch algorithms.
func (lp *LP) dualSimplex() Status {
	m := lp.m
	if !lp.wValid {
		lp.computeDSEWeights()
	}
	lp.pinfEpoch = -1 // x may have changed outside the dual simplex
	cands := make([]ratioCand, 0, 64)
	flips := make([]int, 0, 16)
	degenerate := 0
	cutoffScaled := lp.ObjCutoff
	numTrouble := 0
	lastObjW := math.Inf(-1)
	stalls, perturbLevel := 0, 0
	if lp.didPerturb {
		perturbLevel = 1
	}

	for {
		if lp.MaxIter > 0 && lp.Iter >= lp.MaxIter {
			return IterLimit
		}
		if lp.Iter&63 == 0 && !lp.Deadline.IsZero() && time.Now().After(lp.Deadline) {
			return TimeLimit
		}
		if lp.fac.NeedRefactor(lp.RefactorFreq) {
			var dOld []float64
			if lp.Debug {
				dOld = append([]float64(nil), lp.d...)
			}
			if !lp.refactor() {
				return Numerical
			}
			if lp.Debug {
				mx, mj := 0.0, -1
				for j := range dOld {
					if lp.status[j] != Basic && math.Abs(dOld[j]-lp.d[j]) > mx {
						mx, mj = math.Abs(dOld[j]-lp.d[j]), j
					}
				}
				if mx > 1e-6 {
					println("dual refactor: max d drift", mx, "var", mj, "status", lp.status[mj], "old", dOld[mj], "new", lp.d[mj])
				}
			}
			if bad, fl := lp.makeDualFeasibleShift(math.Inf(1)); bad > 0 {
				return Unknown
			} else if fl {
				lp.computePrimal()
			}
		}
		// Cutoff (only meaningful without perturbation).
		if !lp.perturbed && cutoffScaled < inf && lp.Iter&7 == 0 {
			if lp.Objective() > cutoffScaled {
				return Cutoff
			}
		}

		// Stall detection on the working (perturbed) dual objective.
		if lp.Iter%50 == 0 && lp.Perturb {
			ow := 0.0
			for j, c := range lp.cost {
				ow += c * lp.x[j]
			}
			// Stall: no progress over the best value seen (catches both
			// flat stretches and long cycles where the objective oscillates).
			if ow <= lastObjW+1e-9*(1+math.Abs(ow)) {
				stalls++
				if stalls >= 4 && perturbLevel < 4 {
					perturbLevel++
					lp.perturbCostsScaled(math.Pow(10, float64(perturbLevel-1)))
					stalls = 0
					lastObjW = math.Inf(-1)
				}
			} else {
				stalls = 0
				lastObjW = ow
			}
		}
		if lp.Debug && lp.Iter%500 == 0 {
			ni, si := lp.sumPrimalInfeas()
			println("dual it", lp.Iter, "obj", lp.Objective(), "pinf", ni, si, "perturbed", lp.perturbed, "degen", degenerate)
		}
		// --- Pricing: choose leaving row (DSE).
		if lp.pinfEpoch != lp.xEpoch || len(lp.pinf) != m {
			lp.recomputePinf()
		}
		r := -1
		best := 0.0
		pinf, w := lp.pinf[:m], lp.w[:m]
		for k, v := range pinf {
			if v > best*w[k] {
				best, r = v/w[k], k
			}
		}
		if r < 0 {
			return Optimal
		}
		p := lp.basis[r]
		var dir float64 // +1: leaves to upper, -1: leaves to lower
		var delta float64
		if lp.x[p] > lp.ub[p] {
			dir = 1
			delta = lp.x[p] - lp.ub[p]
		} else {
			dir = -1
			delta = lp.lb[p] - lp.x[p]
		}

		// --- BTRAN: rho = e_r B^-1.
		// The work vectors are cleared through the lists of their nonzeros
		// (hyper-sparse solves never touch the other entries).
		rho := lp.rho
		clearVec(rho[:m], lp.rhoL, lp.rhoOK)
		rho[r] = 1
		lp.unit = append(lp.unit[:0], r)
		rhoNZ := lp.fac.BTRANSp(rho, lp.unit)
		lp.rhoL, lp.rhoOK = append(lp.rhoL[:0], rhoNZ...), true
		wr := 0.0
		for _, i := range rhoNZ {
			wr += rho[i] * rho[i]
		}
		lp.w[r] = wr

		// --- Pivot row.
		cj := lp.pivotRowNZ(rho, lp.rhoL)

		// --- Ratio test (BFRT + Harris).
		//
		// Candidates with |alpha_j| below the pivot tolerance are left out,
		// as they make unstable pivots. But an infeasibility claim (no
		// candidate, or all breakpoints passed) must account for every
		// nonbasic variable: a tiny alpha times a wide range can repair the
		// row. So when the claim is made while such variables were left
		// out, the ratio test is redone with them (tolerance 1e-11).
		pivTol := lp.PivotTol
		var slope float64
		var start int
		var sorted bool
		for pass := 0; ; pass++ {
			cands = cands[:0]
			skipped := false
			tinyRange, tinyInf := 0.0, false // what the skipped variables could repair
			for _, j := range cj {
				a := lp.alphaRow[j]
				v := dir * a
				if lp.lb[j] == lp.ub[j] {
					continue // fixed variables never block
				}
				if len(lp.tabooList) > 0 && lp.taboo[j] {
					continue
				}
				improving := lp.status[j] == AtZero || (lp.status[j] == AtLower && v > 0) || (lp.status[j] == AtUpper && v < 0)
				if !improving {
					continue
				}
				// A variable with a tiny alpha and an infinite range could
				// only repair the row by an absurdly large move when the
				// infeasibility is large: such alphas are rounding noise.
				unboundedMove := lp.status[j] == AtZero || math.IsInf(lp.lb[j], -1) || math.IsInf(lp.ub[j], 1)
				if math.Abs(a) < lp.PivotTol && unboundedMove && delta/math.Abs(a) > maxTinyMove {
					continue
				}
				if math.Abs(a) < pivTol {
					if math.Abs(a) >= tinyPivot {
						skipped = true
						if unboundedMove {
							tinyInf = true
						} else {
							tinyRange += math.Abs(a) * (lp.ub[j] - lp.lb[j])
						}
					}
					continue
				}
				dj := lp.d[j]
				switch lp.status[j] {
				case AtLower:
					cands = append(cands, ratioCand{j, math.Max(dj, 0) / v, math.Abs(a)})
				case AtUpper:
					cands = append(cands, ratioCand{j, math.Min(dj, 0) / v, math.Abs(a)})
				case AtZero:
					cands = append(cands, ratioCand{j, 0, math.Abs(a) * 1e3}) // prefer free vars
				}
			}
			// BFRT: pass breakpoints in increasing ratio order. They are
			// ordered by blocks: the next block of the smallest remaining
			// ratios is selected in O(remaining) (quickselect) and sorted;
			// block sizes double (1, 2, 4, …), so f flips cost about
			// O(n·log f + f·log f) instead of a full sort or f selections.
			// With at most 512 candidates, the former scheme is kept (up to
			// 32 selections, then a sort): same choices as before.
			slope = delta
			flips = flips[:0]
			start = 0
			sorted = false
			blockEnd, block := 0, 1
			if len(cands) <= 512 {
				blockEnd = len(cands) // few candidates: selection, then sort (below)
			}
			for start < len(cands) {
				if len(cands) <= 512 {
					if !sorted {
						if start >= 32 {
							sortRatio(cands[start:])
							sorted = true
						} else {
							mi := start
							for k := start + 1; k < len(cands); k++ {
								if cands[k].ratio < cands[mi].ratio {
									mi = k
								}
							}
							cands[start], cands[mi] = cands[mi], cands[start]
						}
					}
				} else if start == blockEnd {
					rest := cands[start:]
					if block >= len(rest) {
						sortRatio(rest)
						blockEnd = len(cands)
					} else {
						selectRatio(rest, block)
						sortRatio(rest[:block])
						blockEnd = start + block
					}
					block *= 2
					sorted = blockEnd == len(cands) // cands[start:] fully ordered
				}
				c := cands[start]
				j := c.j
				if lp.status[j] != AtZero && !math.IsInf(lp.lb[j], -1) && !math.IsInf(lp.ub[j], 1) {
					ns := slope - c.abs*(lp.ub[j]-lp.lb[j])
					if ns > lp.PrimalTol {
						slope = ns
						flips = append(flips, j)
						start++
						continue
					}
				}
				break
			}
			if start < len(cands) || !skipped || pass > 0 {
				break
			}
			if !tinyInf && slope-tinyRange > lp.PrimalTol {
				break // the skipped variables cannot repair the row either
			}
			if lp.Debug {
				mx := 0.0
				for _, j := range cj {
					if a := math.Abs(lp.alphaRow[j]); a < lp.PivotTol {
						mx = math.Max(mx, a)
					}
				}
				println("dual tiny retry: slope", slope, "tinyRange", tinyRange, "tinyInf", tinyInf, "max tiny |a|", mx)
			}
			pivTol = tinyPivot
			lp.StatTinyRetry++
		}
		if start >= len(cands) {
			if lp.Debug {
				println("dual: all flipped or no candidate; slope", slope, "delta", delta, "ncands", len(cands), "row", r, "var", p)
			}
			// All breakpoints passed: dual unbounded => primal infeasible.
			lp.clearPivotRow(cj)
			return Infeasible
		}
		// Harris pass on remaining candidates.
		thMax := inf
		for _, c := range cands[start:] {
			absd := math.Abs(lp.d[c.j])
			t := (absd + lp.DualTol) / (c.abs)
			if lp.status[c.j] == AtZero {
				t = (absd + lp.DualTol) / (c.abs * 1e-3)
			}
			if t < thMax {
				thMax = t
			}
		}
		q := -1
		qa := 0.0
		for _, c := range cands[start:] {
			if c.ratio > thMax {
				if sorted {
					break
				}
				continue
			}
			if c.abs > qa {
				qa, q = c.abs, c.j
			}
		}
		if q < 0 {
			q = cands[start].j
		}
		// Candidates between start and q's position with ratio <= ratio_q are
		// not flipped; they become slightly dual infeasible (Harris).

		alphaQ := lp.alphaRow[q]

		// --- FTRAN of the entering column, together with the FTRAN of rho
		// needed by the DSE weight update (one pass over the factors).
		acol := lp.col
		tau := lp.tau
		clearVec(tau[:m], lp.tauL, lp.tauOK)
		for _, i := range lp.rhoL {
			tau[i] = rho[i]
		}
		lp.ftranColDSE(q, acol, tau)
		if math.Abs(acol[r]-alphaQ) > 1e-6*(1+math.Abs(alphaQ)) || math.Abs(acol[r]) < 1e-11 {
			if lp.Debug {
				println("dual trouble: row", r, "q", q, "alpha row", alphaQ, "alpha col", acol[r], "updates", lp.fac.NumUpdates())
			}
			lp.clearPivotRow(cj)
			numTrouble++
			lp.StatTrouble++
			if numTrouble > 12 {
				return Numerical
			}
			// Recovery: a fresh factorization first; if the factorization
			// was already fresh, a more stable LU (larger pivot threshold);
			// then, if the mismatch persists, the entering variable is
			// excluded from the ratio tests until the next basis change, and
			// after that the leaving row too.
			if lp.fac.NumUpdates() == 0 {
				switch {
				case lp.fac.Threshold < 0.9:
					lp.fac.Threshold = math.Min(0.9, 3*lp.fac.Threshold)
					lp.StatThreshold++
				case !lp.taboo[q]:
					lp.taboo[q] = true
					lp.tabooList = append(lp.tabooList, q)
				default:
					lp.pinf[r] = 0 // skipped by the pricing until recomputed
				}
			}
			if !lp.refactor() {
				return Numerical
			}
			if bad, fl := lp.makeDualFeasibleShift(math.Inf(1)); bad > 0 {
				return Unknown
			} else if fl {
				lp.computePrimal()
			}
			continue
		}
		arq := acol[r]

		// --- Dual update. If d_q has a slightly wrong sign (Harris), shift
		// its cost so the dual step is exactly zero for it.
		if (lp.status[q] == AtLower && lp.d[q] < 0) || (lp.status[q] == AtUpper && lp.d[q] > 0) || (lp.status[q] == AtZero && lp.d[q] != 0) {
			lp.cost[q] -= lp.d[q]
			lp.d[q] = 0
			lp.perturbed = true
		}
		thetaD := lp.d[q] / alphaQ
		if math.Abs(thetaD) < 1e-12 {
			degenerate++
		} else {
			degenerate = 0
		}
		for _, j := range cj {
			if lp.status[j] != Basic {
				lp.d[j] -= thetaD * lp.alphaRow[j]
			}
		}
		lp.d[q] = 0
		lp.d[p] = -thetaD
		lp.clearPivotRow(cj)

		// --- Bound flips.
		if len(flips) > 0 {
			b := lp.col2 // all zero outside this block
			lp.flipIn = lp.flipIn[:0]
			for _, j := range flips {
				var dx float64
				if lp.status[j] == AtLower {
					lp.status[j] = AtUpper
					dx = lp.ub[j] - lp.lb[j]
				} else {
					lp.status[j] = AtLower
					dx = lp.lb[j] - lp.ub[j]
				}
				lp.x[j] = lp.nonbasicValue(j)
				if j < lp.n {
					for pp, i := range lp.colIdx[j] {
						b[i] += lp.colVal[j][pp] * dx
						lp.flipIn = append(lp.flipIn, i)
					}
				} else {
					b[j-lp.n] -= dx
					lp.flipIn = append(lp.flipIn, j-lp.n)
				}
			}
			// A row may be listed twice, and an entry may cancel to zero:
			// both are fine for the solve.
			for _, k := range lp.fac.FTRANSp(b, lp.flipIn, lu.KindAux) {
				lp.x[lp.basis[k]] -= b[k]
				b[k] = 0
				lp.updPinf(k)
			}
		}

		// --- Primal update.
		var bound float64
		if dir > 0 {
			bound = lp.ub[p]
		} else {
			bound = lp.lb[p]
		}
		thetaP := (lp.x[p] - bound) / arq
		// --- Primal update, infeasibilities and DSE weights, in one pass
		// over the nonzeros of the entering column.
		colNZ := lp.colNZ
		x, basis, lbv, ubv, pinf, wv := lp.x, lp.basis, lp.lb, lp.ub, lp.pinf, lp.w
		ptol := lp.PrimalTol
		for _, k := range colNZ {
			if k == r {
				continue
			}
			ak := acol[k]
			j := basis[k]
			xj := x[j] - thetaP*ak
			x[j] = xj
			var inf float64
			if xj < lbv[j]-ptol {
				inf = lbv[j] - xj
			} else if xj > ubv[j]+ptol {
				inf = xj - ubv[j]
			}
			pinf[k] = inf * inf
			kap := ak / arq
			wk := wv[k] + kap*(kap*wr-2*tau[k])
			if wk < 1e-4 {
				wk = 1e-4
			}
			wv[k] = wk
		}
		x[q] += thetaP
		x[p] = bound
		wv[r] = math.Max(wr/(arq*arq), 1e-4)

		// --- Basis change.
		lp.basis[r] = q
		lp.pos[q] = r
		lp.pos[p] = -1
		lp.status[q] = Basic
		lp.setPart(q, true)
		lp.setPart(p, false)
		for _, j := range lp.tabooList {
			lp.taboo[j] = false
		}
		lp.tabooList = lp.tabooList[:0]
		lp.updPinf(r)
		if dir > 0 {
			lp.status[p] = AtUpper
		} else {
			lp.status[p] = AtLower
		}
		if lp.lb[p] == lp.ub[p] {
			lp.status[p] = AtLower
		}
		lp.Iter++
		if !lp.fac.Update(r, acol) {
			lp.StatUpdFail++
			if !lp.refactor() {
				return Numerical
			}
		}

		// Degeneracy: perturb once if stalling.
		if degenerate > 20 && lp.Perturb && !lp.didPerturb {
			lp.perturbCosts()
			perturbLevel = 1
			degenerate = 0
		}
	}
}
