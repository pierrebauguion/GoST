package simplex

import (
	"gost/internal/lu"
	"math"
	"os"
	"strconv"
)

// column returns the column of variable j (structural or logical).
var minusOne = []float64{-1}

func (lp *LP) column(j int, buf []int) ([]int, []float64) {
	if j < lp.n {
		return lp.colIdx[j], lp.colVal[j]
	}
	buf[0] = j - lp.n
	return buf[:1], minusOne
}

// factorize computes a fresh LU of the basis, repairing singularities by
// substituting logical columns. Returns false on persistent failure.
func (lp *LP) factorize() bool {
	buf := make([]int, 1)
	for attempt := 0; attempt < 5; attempt++ {
		sing := lp.fac.Factorize(lp.m, func(k int) ([]int, []float64) {
			idx, val := lp.column(lp.basis[k], buf)
			if lp.basis[k] >= lp.n {
				// copy since buf is shared
				return []int{idx[0]}, val
			}
			return idx, val
		})
		if sing == nil {
			lp.needFactor = false
			return true
		}
		for t, k := range sing.Positions {
			out := lp.basis[k]
			in := lp.n + sing.Rows[t]
			lp.status[out] = lp.defaultNonbasic(out)
			lp.pos[out] = -1
			lp.x[out] = lp.nonbasicValue(out)
			lp.status[in] = Basic
			lp.partStale = true
			lp.pos[in] = k
			lp.basis[k] = in
			lp.w[k] = 1
		}
	}
	return false
}

// recomputePinf recomputes the squared primal infeasibility of every basic
// position (used by the dual pricing).
func (lp *LP) recomputePinf() {
	m := lp.m
	if cap(lp.pinf) < m {
		lp.pinf = make([]float64, m)
	}
	lp.pinf = lp.pinf[:m]
	for k := 0; k < m; k++ {
		lp.updPinf(k)
	}
	lp.pinfEpoch = lp.xEpoch
}

// updPinf refreshes the infeasibility of basis position k.
func (lp *LP) updPinf(k int) {
	j := lp.basis[k]
	v := lp.x[j]
	var inf float64
	if v < lp.lb[j]-lp.PrimalTol {
		inf = lp.lb[j] - v
	} else if v > lp.ub[j]+lp.PrimalTol {
		inf = v - lp.ub[j]
	}
	lp.pinf[k] = inf * inf
}

// computePrimal recomputes x_B from the nonbasic values.
func (lp *LP) computePrimal() {
	lp.xEpoch++
	m := lp.m
	rhs := lp.col
	lp.colOK = false
	for i := range rhs[:m] {
		rhs[i] = 0
	}
	N := lp.n + m
	for j := 0; j < N; j++ {
		if lp.status[j] == Basic {
			continue
		}
		v := lp.nonbasicValue(j)
		lp.x[j] = v
		if v == 0 {
			continue
		}
		if j < lp.n {
			for p, i := range lp.colIdx[j] {
				rhs[i] -= lp.colVal[j][p] * v
			}
		} else {
			rhs[j-lp.n] += v
		}
	}
	lp.fac.FTRAN(rhs)
	for k := 0; k < m; k++ {
		lp.x[lp.basis[k]] = rhs[k]
	}
}

// computeDual recomputes y and the reduced costs with the working costs.
func (lp *LP) computeDual() {
	lp.computeDualWith(lp.cost)
}

func (lp *LP) computeDualWith(c []float64) {
	m := lp.m
	y := lp.y
	for k := 0; k < m; k++ {
		y[k] = c[lp.basis[k]]
	}
	lp.fac.BTRAN(y)
	for j := 0; j < lp.n; j++ {
		if lp.status[j] == Basic {
			lp.d[j] = 0
			continue
		}
		s := c[j]
		for p, i := range lp.colIdx[j] {
			s -= lp.colVal[j][p] * y[i]
		}
		lp.d[j] = s
	}
	for i := 0; i < m; i++ {
		j := lp.n + i
		if lp.status[j] == Basic {
			lp.d[j] = 0
		} else {
			lp.d[j] = c[j] + y[i]
		}
	}
}

// primalInfeas returns the infeasibility of basic variable j (>0 if
// violated): negative distance below lower is returned as positive.
func (lp *LP) infeasOf(j int) float64 {
	v := lp.x[j]
	if v < lp.lb[j]-lp.PrimalTol {
		return lp.lb[j] - v
	}
	if v > lp.ub[j]+lp.PrimalTol {
		return v - lp.ub[j]
	}
	return 0
}

// sumPrimalInfeas returns the number and sum of basic infeasibilities.
func (lp *LP) sumPrimalInfeas() (int, float64) {
	cnt, sum := 0, 0.0
	for _, j := range lp.basis {
		if v := lp.infeasOf(j); v > 0 {
			cnt++
			sum += v
		}
	}
	return cnt, sum
}

// dualInfeasible reports whether nonbasic j has a reduced cost of the wrong
// sign (beyond tolerance).
func (lp *LP) dualInfeasible(j int) bool {
	d := lp.d[j]
	switch lp.status[j] {
	case AtLower:
		if lp.lb[j] == lp.ub[j] {
			return false
		}
		return d < -lp.DualTol
	case AtUpper:
		if lp.lb[j] == lp.ub[j] {
			return false
		}
		return d > lp.DualTol
	case AtZero:
		return math.Abs(d) > lp.DualTol
	}
	return false
}

// makeDualFeasible flips boxed nonbasic variables with wrong-sign reduced
// costs. It returns the number of remaining dual infeasibilities (non-boxed)
// and whether any flip occurred.
func (lp *LP) makeDualFeasible() (int, bool) {
	return lp.makeDualFeasibleShift(0)
}

// makeDualFeasibleShift is makeDualFeasible that additionally removes
// remaining dual infeasibilities of magnitude <= maxShift by shifting costs
// (the shift is undone by removePerturbation).
func (lp *LP) makeDualFeasibleShift(maxShift float64) (int, bool) {
	N := lp.n + lp.m
	bad := 0
	flipped := false
	for j := 0; j < N; j++ {
		if lp.status[j] == Basic || !lp.dualInfeasible(j) {
			continue
		}
		boxed := !math.IsInf(lp.lb[j], -1) && !math.IsInf(lp.ub[j], 1)
		if boxed {
			if lp.status[j] == AtLower {
				lp.status[j] = AtUpper
			} else {
				lp.status[j] = AtLower
			}
			lp.x[j] = lp.nonbasicValue(j)
			flipped = true
			continue
		}
		// One-sided bounds: move to the finite bound with the right sign if
		// possible (e.g. AtZero free var with d>0 but finite lb).
		if lp.d[j] > 0 && !math.IsInf(lp.lb[j], -1) {
			lp.status[j] = AtLower
			lp.x[j] = lp.lb[j]
			flipped = true
			continue
		}
		if lp.d[j] < 0 && !math.IsInf(lp.ub[j], 1) {
			lp.status[j] = AtUpper
			lp.x[j] = lp.ub[j]
			flipped = true
			continue
		}
		if math.Abs(lp.d[j]) <= maxShift*(1+math.Abs(lp.costOrig[j])) {
			lp.cost[j] -= lp.d[j]
			lp.d[j] = 0
			lp.perturbed = true
			continue
		}
		bad++
	}
	return bad, flipped
}

// perturbCosts applies a small random cost perturbation in the direction
// that preserves dual feasibility.
func (lp *LP) perturbCosts() { lp.perturbCostsScaled(1) }

// PerturbMode selects the perturbation magnitude rule (for experiments).
var PerturbMode = int(envFloatSimplex("GOST_PERTURB", 1))

// perturbBase returns the base cost perturbation for a largest cost cmax.
// Like HiGHS, large cost ranges are damped (fourth root) so the
// perturbation stays small relative to the costs; a large perturbation
// leaves many dual infeasibilities to clean up with the primal simplex.
func (lp *LP) perturbBase(cmax float64) float64 {
	if PerturbMode == 0 {
		return 5e-7 * math.Max(1, math.Min(cmax, 1e3))
	}
	c := cmax
	switch {
	case c > 100:
		c = math.Sqrt(math.Sqrt(c))
	case c > 1:
		c = math.Sqrt(c)
	}
	return 5e-7 * math.Max(1, c)
}

// perturbCostsScaled perturbs nonbasic costs by base*scale magnitudes.
func (lp *LP) perturbCostsScaled(scale float64) {
	N := lp.n + lp.m
	cmax := 0.0
	for j := 0; j < lp.n; j++ {
		cmax = math.Max(cmax, math.Abs(lp.costOrig[j]))
	}
	base := scale * lp.perturbBase(cmax)
	for j := 0; j < N; j++ {
		if lp.lb[j] == lp.ub[j] {
			continue
		}
		xi := base * (1 + math.Abs(lp.costOrig[j])) * (1 + lp.rng.Float64())
		if j >= lp.n {
			xi *= 0.1
		}
		// Only nonbasic costs are perturbed so that y is unchanged and the
		// reduced costs move exactly by xi in the dual feasible direction.
		switch lp.status[j] {
		case AtLower:
			lp.cost[j] += xi
			lp.d[j] += xi
		case AtUpper:
			lp.cost[j] -= xi
			lp.d[j] -= xi
		}
	}
	lp.perturbed = true
	lp.didPerturb = true
	lp.StatPerturb++
}

func (lp *LP) removePerturbation() {
	copy(lp.cost, lp.costOrig)
	lp.perturbed = false
	lp.didPerturb = false
}

// computeDSEWeights computes exact dual steepest-edge weights ||e_r B^-1||^2.
func (lp *LP) computeDSEWeights() {
	m := lp.m
	allLogical := true
	for k := 0; k < m; k++ {
		if lp.basis[k] < lp.n {
			allLogical = false
			break
		}
	}
	if allLogical || m > 5000 {
		for k := range lp.w[:m] {
			lp.w[k] = 1
		}
		lp.wValid = true
		return
	}
	r := lp.rho
	lp.rhoOK = false
	for k := 0; k < m; k++ {
		for i := range r[:m] {
			r[i] = 0
		}
		r[k] = 1
		lp.fac.BTRAN(r)
		s := 0.0
		for _, v := range r[:m] {
			s += v * v
		}
		lp.w[k] = s
	}
	lp.wValid = true
}

// FillStats accumulates fill-in statistics over all refactorizations
// (benchmark aid, tests/bench). Off by default: a shared counter written
// by every LP would be a data race between concurrent solves.
var (
	FillStats   struct{ Refactors, L, U, Eta, M int }
	RecordFills bool
)

// refactor refactorizes and recomputes primal and dual values.
func (lp *LP) refactor() bool {
	if RecordFills {
		l, u, e := lp.fac.FillIn()
		FillStats.Refactors++
		FillStats.L += l
		FillStats.U += u
		FillStats.Eta += e
		FillStats.M += lp.m
	}
	if !lp.factorize() {
		return false
	}
	lp.computePrimal()
	lp.computeDual()
	return true
}

// pivotRow computes alpha_j = rho^T a_j for all nonbasic j into alphaRow and
// returns the list of nonbasic indices with nonzero alpha in candJ.
//
// Row-wise computation (sum over the rows i with rho_i != 0) uses a
// partitioned row-wise copy of A: in each row, the entries of nonbasic
// columns come first, so the loop never touches basic columns. The
// partition is maintained incrementally at each basis change (setPart) and
// rebuilt when the basis was changed by other means (partStale).
func (lp *LP) pivotRow(rho []float64) []int {
	return lp.pivotRowNZ(rho, nil)
}

// pivotRowNZ is pivotRow with the nonzeros of rho listed in nz (nil: scan
// rho).
func (lp *LP) pivotRowNZ(rho []float64, nz []int) []int {
	n, m := lp.n, lp.m
	ar := lp.alphaRow
	lp.candJ = lp.candJ[:0]
	if len(lp.prMark) < n || !lp.flatOK {
		lp.buildFlat()
	} else if lp.partStale {
		lp.syncPart()
	}
	// Choose row-wise or column-wise computation by estimated work.
	rowWork := 0
	rs, nb := lp.csrStart, lp.csrNB
	rho = rho[:m]
	if nz == nil {
		lp.rhoScan = lp.rhoScan[:0]
		for i, v := range rho {
			if v != 0 {
				lp.rhoScan = append(lp.rhoScan, i)
			}
		}
		nz = lp.rhoScan
	}
	lp.rhoNZ = nz // not owned: only read until the next call
	for _, i := range nz {
		rowWork += nb[i] - rs[i]
	}
	if float64(rowWork) < rowColRatio*float64(lp.nnzNB)+float64(n)/4 {
		mark := lp.prMark
		cols, vals := lp.csrCol, lp.csrVal
		for _, i := range lp.rhoNZ {
			ri := rho[i]
			idx := cols[rs[i]:nb[i]]
			val := vals[rs[i]:nb[i]]
			val = val[:len(idx)]
			for k, j := range idx {
				if !mark[j] {
					mark[j] = true
					lp.candJ = append(lp.candJ, j)
				}
				ar[j] += ri * val[k]
			}
		}
		q := 0
		for _, j := range lp.candJ {
			mark[j] = false
			if ar[j] != 0 && lp.status[j] != Basic {
				lp.candJ[q] = j
				q++
			} else {
				ar[j] = 0
			}
		}
		lp.candJ = lp.candJ[:q]
	} else {
		cs, rows, vals := lp.cscStart, lp.cscRow, lp.cscVal
		st := lp.status[:n]
		for j, sj := range st {
			if sj == Basic {
				continue
			}
			idx := rows[cs[j]:cs[j+1]]
			val := vals[cs[j]:cs[j+1]]
			val = val[:len(idx)]
			s := 0.0
			for k, i := range idx {
				s += rho[i] * val[k]
			}
			if s != 0 {
				ar[j] = s
				lp.candJ = append(lp.candJ, j)
			}
		}
	}
	for _, i := range lp.rhoNZ {
		j := n + i
		if lp.status[j] != Basic {
			ar[j] = -rho[i]
			lp.candJ = append(lp.candJ, j)
		}
	}
	return lp.candJ
}

// buildFlat builds contiguous CSC/CSR copies of the scaled matrix for the
// pivot row computation; the CSR copy is partitioned by the current basis.
func (lp *LP) buildFlat() {
	n, m := lp.n, lp.m
	lp.prMark = make([]bool, n)
	nnz := 0
	for j := 0; j < n; j++ {
		nnz += len(lp.colIdx[j])
	}
	lp.nnzA = nnz
	lp.cscStart = append(lp.cscStart[:0], 0)
	lp.cscRow = lp.cscRow[:0]
	lp.cscVal = lp.cscVal[:0]
	for j := 0; j < n; j++ {
		lp.cscRow = append(lp.cscRow, lp.colIdx[j]...)
		lp.cscVal = append(lp.cscVal, lp.colVal[j]...)
		lp.cscStart = append(lp.cscStart, len(lp.cscRow))
	}
	// CSR: row lengths, then fill from the columns (nonbasic columns
	// first, so that they land at the beginning of each row).
	lp.csrStart = resizeIntsS(lp.csrStart, m+1)
	for i := range lp.csrStart {
		lp.csrStart[i] = 0
	}
	for _, i := range lp.cscRow {
		lp.csrStart[i+1]++
	}
	for i := 0; i < m; i++ {
		lp.csrStart[i+1] += lp.csrStart[i]
	}
	lp.csrCol = resizeIntsS(lp.csrCol, nnz)
	lp.csrVal = resizeFloatsS(lp.csrVal, nnz)
	lp.csrPos = resizeIntsS(lp.csrPos, nnz)
	lp.csrToCsc = resizeIntsS(lp.csrToCsc, nnz)
	lp.csrNB = resizeIntsS(lp.csrNB, m)
	copy(lp.csrNB, lp.csrStart[:m]) // fill pointer
	if len(lp.partBasic) < n {
		lp.partBasic = make([]bool, n)
	}
	lp.partBasic = lp.partBasic[:n]
	lp.nnzNB = 0
	for pass := 0; pass < 2; pass++ {
		for j := 0; j < n; j++ {
			basic := lp.status[j] == Basic
			if basic != (pass == 1) {
				continue
			}
			lp.partBasic[j] = basic
			if !basic {
				lp.nnzNB += lp.cscStart[j+1] - lp.cscStart[j]
			}
			for q := lp.cscStart[j]; q < lp.cscStart[j+1]; q++ {
				i := lp.cscRow[q]
				p := lp.csrNB[i]
				lp.csrNB[i]++
				lp.csrCol[p] = j
				lp.csrVal[p] = lp.cscVal[q]
				lp.csrPos[q] = p
				lp.csrToCsc[p] = q
			}
		}
		if pass == 0 {
			// end of the nonbasic part of each row
			lp.csrEndNB = resizeIntsS(lp.csrEndNB, m)
			copy(lp.csrEndNB, lp.csrNB)
		}
	}
	lp.csrNB, lp.csrEndNB = lp.csrEndNB, lp.csrNB
	lp.flatOK = true
	lp.partStale = false
}

// setPart moves the entries of structural column j to the basic or the
// nonbasic part of their rows.
func (lp *LP) setPart(j int, basic bool) {
	if j >= lp.n || !lp.flatOK || lp.partBasic[j] == basic {
		return
	}
	lp.partBasic[j] = basic
	cnt := lp.cscStart[j+1] - lp.cscStart[j]
	if basic {
		lp.nnzNB -= cnt
	} else {
		lp.nnzNB += cnt
	}
	for q := lp.cscStart[j]; q < lp.cscStart[j+1]; q++ {
		i := lp.cscRow[q]
		p := lp.csrPos[q]
		var t int // position to swap with
		if basic {
			lp.csrNB[i]--
			t = lp.csrNB[i] // last nonbasic entry
		} else {
			t = lp.csrNB[i] // first basic entry
			lp.csrNB[i]++
		}
		if t != p {
			lp.csrCol[p], lp.csrCol[t] = lp.csrCol[t], lp.csrCol[p]
			lp.csrVal[p], lp.csrVal[t] = lp.csrVal[t], lp.csrVal[p]
			qt := lp.csrToCsc[t]
			lp.csrToCsc[p], lp.csrToCsc[t] = qt, q
			lp.csrPos[qt], lp.csrPos[q] = p, t
		}
	}
}

// syncPart brings the partition in line with the basis after changes not
// made through setPart.
func (lp *LP) syncPart() {
	for j := 0; j < lp.n; j++ {
		lp.setPart(j, lp.status[j] == Basic)
	}
	lp.partStale = false
}

func resizeIntsS(a []int, n int) []int {
	if cap(a) < n {
		return make([]int, n)
	}
	return a[:n]
}

func resizeFloatsS(a []float64, n int) []float64 {
	if cap(a) < n {
		return make([]float64, n)
	}
	return a[:n]
}

func (lp *LP) clearPivotRow(cands []int) {
	for _, j := range cands {
		lp.alphaRow[j] = 0
	}
}

// ftranCol computes B^-1 a_j into out (len m).
func (lp *LP) ftranCol(j int, out []float64) {
	lp.colOK = false
	for i := range out[:lp.m] {
		out[i] = 0
	}
	if j < lp.n {
		for p, i := range lp.colIdx[j] {
			out[i] = lp.colVal[j][p]
		}
	} else {
		out[j-lp.n] = -1
	}
	lp.colNZ = lp.fac.FTRANCol(out)
}

// ftranColDSE is ftranCol for column j into out, together with an FTRAN of
// tau (in place, nonzeros in lp.rhoL). Both solves are hyper-sparse when
// their densities allow it, otherwise they share one dense pass. The lists
// of the nonzeros of the results are kept in lp.colL and lp.tauL.
func (lp *LP) ftranColDSE(j int, out, tau []float64) {
	clearVec(out[:lp.m], lp.colL, lp.colOK)
	lp.colIn = lp.colIn[:0]
	if j < lp.n {
		for p, i := range lp.colIdx[j] {
			out[i] = lp.colVal[j][p]
		}
		lp.colIn = append(lp.colIn, lp.colIdx[j]...)
	} else {
		out[j-lp.n] = -1
		lp.colIn = append(lp.colIn, j-lp.n)
	}
	var tauNZ []int
	if lp.fac.WouldHyper(lu.KindColumn, len(lp.colIn)) || lp.fac.WouldHyper(lu.KindDSE, len(lp.rhoL)) {
		lp.colNZ = lp.fac.FTRANSp(out, lp.colIn, lu.KindColumn)
		tauNZ = lp.fac.FTRANSp(tau, lp.rhoL, lu.KindDSE)
	} else {
		lp.colNZ, tauNZ = lp.fac.FTRANColDSE(out, tau)
	}
	lp.colL, lp.colOK = append(lp.colL[:0], lp.colNZ...), true
	lp.tauL, lp.tauOK = append(lp.tauL[:0], tauNZ...), true
}

// clearVec zeroes v: only the listed entries when ok (the others are known
// to be zero), all of them otherwise.
func clearVec(v []float64, list []int, ok bool) {
	if !ok {
		clear(v)
		return
	}
	for _, i := range list {
		v[i] = 0
	}
}

// TableauRow computes the row of B^-1 A for the basic variable at basis
// position r, in original units: x_B[r] + sum_j alpha_j x_j = beta, for
// nonbasic j (structural j < n, logical n+i). It returns the indices and
// coefficients of nonbasic variables.
func (lp *LP) TableauRow(r int) ([]int, []float64) {
	rho := lp.rho
	lp.rhoOK = false
	for i := range rho[:lp.m] {
		rho[i] = 0
	}
	rho[r] = 1
	lp.fac.BTRAN(rho)
	lp.partStale = true // the basis may have been changed from outside
	cands := lp.pivotRow(rho)
	sb := lp.sc[lp.basis[r]]
	idx := make([]int, 0, len(cands))
	val := make([]float64, 0, len(cands))
	for _, j := range cands {
		a := lp.alphaRow[j]
		if math.Abs(a) > 1e-12 {
			idx = append(idx, j)
			val = append(val, a*sb/lp.sc[j])
		}
	}
	lp.clearPivotRow(cands)
	return idx, val
}

// Refresh takes a fresh factorization of the current basis and recomputes
// primal and dual values (e.g. before deriving cuts from tableau rows).
func (lp *LP) Refresh() bool {
	if lp.fac.NumUpdates() == 0 && !lp.needFactor {
		return true
	}
	return lp.refactor()
}

// BasisVar returns the variable at basis position r.
func (lp *LP) BasisVar(r int) int { return lp.basis[r] }

// VarValue returns the value of any variable (structural or logical) in
// original units.
func (lp *LP) VarValue(j int) float64 { return lp.x[j] * lp.sc[j] }

// VarBounds returns bounds of any variable in original units.
func (lp *LP) VarBounds(j int) (float64, float64) {
	return lp.lb[j] * lp.sc[j], lp.ub[j] * lp.sc[j]
}

// RowCoefs returns the original-unit coefficients of row i.
func (lp *LP) RowCoefs(i int) ([]int, []float64) {
	s := lp.sc[lp.n+i]
	idx := lp.rowIdx[i]
	val := make([]float64, len(idx))
	for p, j := range idx {
		val[p] = lp.rowVal[i][p] * s / lp.sc[j]
	}
	return idx, val
}

func envFloatSimplex(name string, def float64) float64 {
	if v, err := strconv.ParseFloat(os.Getenv(name), 64); err == nil {
		return v
	}
	return def
}

// rowColRatio: the pivot row is computed row-wise when the work (entries of
// nonbasic columns in the rows with rho_i != 0) is below this fraction of
// the nonbasic nonzeros (plus n/4), column-wise otherwise.
var rowColRatio = envFloatSimplex("GOST_ROWCOL", 0.5)
