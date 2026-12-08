package presolve

// Parallel rows and dominated duplicate columns.
//
// Parallel rows: two rows whose coefficients are proportional (row k =
// λ·row i) describe the same linear form; the bounds of row k, divided by
// λ, are intersected with those of row i and row k is removed. Common in
// generated models (the same constraint written twice, or a ≤ and a ≥
// half of an equality).
//
// Duplicate binary columns: two binary columns with identical
// coefficients in every remaining row. If some row forbids setting both to
// 1 (a ≤ row with a > 0 where the two together exceed the right-hand side
// even with the other variables at their minimum — e.g. any row of a set
// partitioning or set packing model), an optimal solution never needs the
// more expensive one: whenever it is 1, the other is 0 and can replace it
// at no greater cost with the same row activities. It is fixed to 0. Set
// partitioning models (nw04, air05: thousands of identical columns with
// different costs) shrink a lot.
//
// Both reductions keep the primal postsolve trivial: a removed row needs
// nothing, a fixed column has its value.

import (
	"encoding/binary"
	"math"
	"sort"
)

// sortedRow returns the entries of row i by column index.
func (ps *presolver) sortedRow(i int) []entry {
	r := append([]entry(nil), ps.rows[i]...)
	sort.Slice(r, func(a, b int) bool { return r[a].j < r[b].j })
	return r
}

// parallelRows removes rows proportional to another row, tightening the
// kept row's bounds. Returns Infeasible if the merged bounds are empty.
func (ps *presolver) parallelRows() Status {
	type cand struct {
		i     int
		r     []entry
		scale float64 // row i = scale * normalized row
	}
	groups := map[string][]cand{}
	buf := make([]byte, 0, 256)
	for i := range ps.rowAlive {
		if !ps.rowAlive[i] || len(ps.rows[i]) < 2 {
			continue
		}
		r := ps.sortedRow(i)
		s := r[0].v
		buf = buf[:0]
		for _, e := range r {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(e.j))
			// normalized coefficient rounded to ~1e-9 relative for the key;
			// candidates are checked exactly below
			buf = binary.LittleEndian.AppendUint64(buf, uint64(int64(math.Round(e.v/s*1e9))))
		}
		k := string(buf)
		groups[k] = append(groups[k], cand{i, r, s})
	}
	for _, g := range groups {
		if len(g) < 2 {
			continue
		}
		base := g[0]
		for _, c := range g[1:] {
			if !ps.rowAlive[c.i] || !ps.rowAlive[base.i] {
				continue
			}
			// c = lambda * base, check exactly
			lambda := c.scale / base.scale
			ok := len(c.r) == len(base.r)
			for k := 0; ok && k < len(c.r); k++ {
				if c.r[k].j != base.r[k].j || math.Abs(c.r[k].v-lambda*base.r[k].v) > 1e-12*math.Max(1, math.Abs(c.r[k].v)) {
					ok = false
				}
			}
			if !ok {
				continue
			}
			// bounds of c expressed on base: base = c / lambda
			lo, up := ps.rl[c.i]/lambda, ps.ru[c.i]/lambda
			if lambda < 0 {
				lo, up = up, lo
			}
			if isInf(ps.rl[c.i]) {
				if lambda > 0 {
					lo = math.Inf(-1)
				} else {
					up = math.Inf(1)
				}
			}
			if isInf(ps.ru[c.i]) {
				if lambda > 0 {
					up = math.Inf(1)
				} else {
					lo = math.Inf(-1)
				}
			}
			nl, nu := math.Max(ps.rl[base.i], lo), math.Min(ps.ru[base.i], up)
			if nl > nu+1e-9*math.Max(1, math.Abs(nu)) {
				return Infeasible
			}
			if nl > nu {
				nl = nu
			}
			ps.rl[base.i], ps.ru[base.i] = nl, nu
			ps.removeRow(c.i)
			ps.res.ParallelRows++
		}
	}
	return Reduced
}

// duplicateBinaries fixes to 0 the more expensive of two binary columns
// with identical coefficients in all alive rows when a row forbids both
// at 1 (see the package comment above).
func (ps *presolver) duplicateBinaries() {
	groups := map[string][]int{}
	buf := make([]byte, 0, 256)
	type rc struct {
		i int
		v float64
	}
	// Column-wise copy of the alive rows (rows are in increasing order).
	cols := make([][]rc, len(ps.colAlive))
	for i := range ps.rowAlive {
		if !ps.rowAlive[i] {
			continue
		}
		for _, e := range ps.rows[i] {
			if e.v != 0 && ps.colAlive[e.j] && ps.integer[e.j] && ps.lo[e.j] == 0 && ps.up[e.j] == 1 {
				cols[e.j] = append(cols[e.j], rc{i, e.v})
			}
		}
	}
	for j, col := range cols {
		if len(col) == 0 {
			continue
		}
		buf = buf[:0]
		for _, e := range col {
			buf = binary.LittleEndian.AppendUint32(buf, uint32(e.i))
			buf = binary.LittleEndian.AppendUint64(buf, math.Float64bits(e.v))
		}
		k := string(buf)
		groups[k] = append(groups[k], j)
	}
	for _, g := range groups {
		if len(g) < 2 {
			continue
		}
		// One "packing" row suffices for the whole group: identical columns
		// share their rows. Find a row where two of them exceed the side.
		j0 := g[0]
		packing := false
		for _, e := range cols[j0] {
			i, a := e.i, e.v
			minA, maxA, minInf, maxInf := ps.activity(i)
			// activities with j0 and a twin at 0 (their bounds are [0, 1])
			if a > 0 && !isInf(ps.ru[i]) && minInf == 0 && minA+2*a > ps.ru[i]+1e-9 {
				packing = true
				break
			}
			if a < 0 && !isInf(ps.rl[i]) && maxInf == 0 && maxA+2*a < ps.rl[i]-1e-9 {
				packing = true
				break
			}
		}
		if !packing {
			continue
		}
		// keep the cheapest (minimization); ties: the smallest index
		best := g[0]
		for _, j := range g[1:] {
			if ps.obj[j] < ps.obj[best] || (ps.obj[j] == ps.obj[best] && j < best) {
				best = j
			}
		}
		for _, j := range g {
			if j != best && ps.colAlive[j] {
				ps.fixCol(j, 0)
				ps.res.DuplicateCols++
			}
		}
	}
}
