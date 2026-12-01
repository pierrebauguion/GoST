package lu

// Hyper-sparse FTRAN and BTRAN (Forrest–Tomlin factor).
//
// When the right-hand side has few nonzeros and the result is expected to
// be sparse too (typical of large sparse LPs and of the LPs solved in
// branch-and-bound), a dense triangular solve wastes most of its time
// scanning zeros: every pass costs O(m). The hyper-sparse solves first find
// the entries that can become nonzero — the nodes reachable from the
// nonzeros of the right-hand side in the graph of the triangular factor
// (Gilbert–Peierls) — by a depth-first search, then do the numerical work on
// those entries only, in a topological order of the search.
//
// The choice between the dense and the hyper-sparse solve is made per kind
// of solve (entering column, DSE vector, ...) from the density of the input
// and a running average of the density of the past results, as in HiGHS.

// Solve kinds, each with its own density history.
const (
	KindColumn = iota // FTRAN of the entering column (spike saved)
	KindDSE           // FTRAN of the dual steepest-edge vector
	KindAux           // other FTRANs (bound flips, ...)
	KindRow           // BTRAN of a unit vector (pivot row)
	numKinds
)

// Thresholds of the hyper-sparse choice: input density and predicted
// output density below which the hyper-sparse solve is used.
var (
	HyperIn  = envFloat("GOST_HYPERIN", 0.10)
	HyperOut = envFloat("GOST_HYPEROUT", 0.10)
	HyperOff = envFloat("GOST_HYPEROFF", 0) != 0
)

// hsState holds the work arrays of the hyper-sparse solves.
type hsState struct {
	mark  []int32 // visit marks (generation numbers)
	gen   int32
	fv    []int // DFS frames: node, next arena index, arena start, end
	fc    []int
	fs    []int
	fe    []int
	arena []int // neighbour lists of the nodes on the DFS stack
	topo  []int
	list  []int
	sl    []int
	z     []float64 // step-space work, all zero between calls
	hist  [numKinds]float64
	out   [numKinds][]int
}

func (h *hsState) init(m int) {
	if len(h.mark) != m {
		h.mark = make([]int32, m)
		h.gen = 0
		h.z = make([]float64, m)
		for k := range h.hist {
			h.hist[k] = 1 // start dense until results show sparsity
		}
	}
}

// next returns a fresh generation number for the marks.
func (h *hsState) next() int32 {
	h.gen++
	if h.gen == 1<<30 {
		for i := range h.mark {
			h.mark[i] = 0
		}
		h.gen = 1
	}
	return h.gen
}

// dfs returns the nodes reachable from starts in the graph whose
// adjacency is given by adj (which appends the neighbours of v to the
// arena), in topological order: a node comes before every node it points
// to.
func (h *hsState) dfs(starts []int, adj func(v int, arena []int) []int) []int {
	g := h.next()
	h.topo = h.topo[:0]
	h.arena = h.arena[:0]
	for _, s0 := range starts {
		if h.mark[s0] == g {
			continue
		}
		h.mark[s0] = g
		s := len(h.arena)
		h.arena = adj(s0, h.arena)
		h.fv = append(h.fv[:0], s0)
		h.fc = append(h.fc[:0], s)
		h.fs = append(h.fs[:0], s)
		h.fe = append(h.fe[:0], len(h.arena))
		for len(h.fv) > 0 {
			top := len(h.fv) - 1
			if h.fc[top] < h.fe[top] {
				w := h.arena[h.fc[top]]
				h.fc[top]++
				if h.mark[w] != g {
					h.mark[w] = g
					s := len(h.arena)
					h.arena = adj(w, h.arena)
					h.fv = append(h.fv, w)
					h.fc = append(h.fc, s)
					h.fs = append(h.fs, s)
					h.fe = append(h.fe, len(h.arena))
				}
				continue
			}
			h.topo = append(h.topo, h.fv[top])
			h.arena = h.arena[:h.fs[top]]
			h.fv, h.fc, h.fs, h.fe = h.fv[:top], h.fc[:top], h.fs[:top], h.fe[:top]
		}
	}
	// Reverse postorder = topological order.
	t := h.topo
	for a, b := 0, len(t)-1; a < b; a, b = a+1, b-1 {
		t[a], t[b] = t[b], t[a]
	}
	return t
}

// useHyper tells whether a solve of the given kind with nin input nonzeros
// should be hyper-sparse.
func (f *Factor) useHyper(kind, nin int) bool {
	if HyperOff || !f.ft.on {
		return false
	}
	m := float64(f.m)
	return float64(nin) < HyperIn*m && f.hs.hist[kind] < HyperOut
}

// record updates the density history of a kind of solve.
func (f *Factor) record(kind, nout int) {
	f.hs.hist[kind] = 0.9*f.hs.hist[kind] + 0.1*float64(nout)/float64(f.m)
}

// FTRANSp solves B x = b in place. On input the nonzeros of b (indexed by
// rows) are listed in nz — b must be zero elsewhere; on output x is indexed
// by basis positions and the returned list holds the positions of its
// nonzeros (valid until the next solve of the same kind). With kind
// KindColumn the spike of the next Update is saved.
func (f *Factor) FTRANSp(b []float64, nz []int, kind int) []int {
	f.hs.init(f.m)
	out := f.hs.out[kind][:0]
	save := kind == KindColumn
	if f.useHyper(kind, len(nz)) {
		out = f.ftranHyper(b, nz, save, out)
	} else {
		f.nzOut = &out
		if f.ft.on {
			f.ftranFT(b, save)
			if save {
				f.ft.spikeNZ = nil // dense spike
			}
		} else {
			f.FTRAN(b)
			for i, v := range b[:f.m] {
				if v != 0 {
					out = append(out, i)
				}
			}
		}
		f.nzOut = nil
	}
	f.record(kind, len(out))
	f.hs.out[kind] = out
	return out
}

// BTRANSp solves B^T y = d in place. On input d is indexed by basis
// positions with its nonzeros listed in nz (zero elsewhere); on output y
// is indexed by rows and the returned list holds the rows of its nonzeros
// (valid until the next BTRANSp).
func (f *Factor) BTRANSp(d []float64, nz []int) []int {
	f.hs.init(f.m)
	out := f.hs.out[KindRow][:0]
	if f.useHyper(KindRow, len(nz)) {
		out = f.btranHyper(d, nz, out)
	} else if f.ft.on {
		f.nzOut = &out
		f.btranFT(d)
		f.nzOut = nil
	} else {
		f.BTRAN(d)
		for i, v := range d[:f.m] {
			if v != 0 {
				out = append(out, i)
			}
		}
	}
	f.record(KindRow, len(out))
	f.hs.out[KindRow] = out
	return out
}

// ftranHyper is the hyper-sparse ftranFT.
func (f *Factor) ftranHyper(b []float64, nz []int, save bool, out []int) []int {
	ft := &f.ft
	h := &f.hs
	step := f.step

	// L: rows reachable from the nonzeros of b; the column of L at the
	// step of row r scatters into the rows lIdx.
	lStart, lIdx, lVal := f.lStart, f.lIdx, f.lVal
	rows := h.dfs(nz, func(r int, a []int) []int {
		t := step[r]
		return append(a, lIdx[lStart[t]:lStart[t+1]]...)
	})
	for _, r := range rows {
		v := b[r]
		if v == 0 {
			continue
		}
		t := step[r]
		idx := lIdx[lStart[t]:lStart[t+1]]
		val := lVal[lStart[t]:lStart[t+1]]
		val = val[:len(idx)]
		for i, k := range idx {
			b[k] -= val[i] * v
		}
	}
	// The candidate rows, marked (rows of the DFS are still marked with
	// the current generation).
	list := append(h.list[:0], rows...)
	g := h.gen
	// R: row etas, in creation order. A target that becomes nonzero is
	// added to the list.
	for e, tg := range ft.rTarget {
		idx := ft.rIdx[ft.rStart[e]:ft.rStart[e+1]]
		val := ft.rVal[ft.rStart[e]:ft.rStart[e+1]]
		val = val[:len(idx)]
		s := 0.0
		for i, k := range idx {
			s += val[i] * b[k]
		}
		if s != 0 {
			b[tg] -= s
			if h.mark[tg] != g {
				h.mark[tg] = g
				list = append(list, tg)
			}
		}
	}
	if save {
		sp := ft.spike
		if ft.spikeNZ == nil {
			for i := range sp {
				sp[i] = 0
			}
		} else {
			for _, r := range ft.spikeNZ {
				sp[r] = 0
			}
		}
		ft.spikeNZ = ft.spikeNZ[:0]
		for _, r := range list {
			if v := b[r]; v != 0 {
				sp[r] = v
				ft.spikeNZ = append(ft.spikeNZ, r)
			}
		}
		if ft.spikeNZ == nil {
			ft.spikeNZ = []int{} // sparse, empty
		}
		ft.haveSpike = true
	}
	// U, in step space: move the values to z (b is cleared, since its
	// index space changes from rows to positions).
	z := h.z
	sl := h.sl[:0]
	for _, r := range list {
		v := b[r]
		b[r] = 0
		if v != 0 {
			t := step[r]
			z[t] = v
			sl = append(sl, t)
		}
	}
	uStart, uIdx, uVal := f.uStart, f.uIdx, f.uVal
	colCur, rowClear, invDiag := ft.colCur, ft.rowClear, ft.invDiag
	spStart, spRow, spVal := ft.spStart, ft.spRow, ft.spVal
	// Void entries (static entries of cleared rows, spike entries of rows
	// cleared after the spike) are left out: they would create cycles.
	steps := h.dfs(sl, func(k int, a []int) []int {
		if id := colCur[k]; id < 0 {
			for _, t := range uIdx[uStart[k]:uStart[k+1]] {
				if rowClear[t] < -1 {
					a = append(a, t)
				}
			}
			return a
		} else {
			for q := spStart[id]; q < spStart[id+1]; q++ {
				if t := spRow[q]; id > rowClear[t] {
					a = append(a, int(t))
				}
			}
			return a
		}
	})
	for _, k := range steps {
		v := z[k]
		if v == 0 {
			continue
		}
		v *= invDiag[k]
		z[k] = v
		if id := colCur[k]; id < 0 {
			idx := uIdx[uStart[k]:uStart[k+1]]
			val := uVal[uStart[k]:uStart[k+1]]
			val = val[:len(idx)]
			for i, t := range idx {
				z[t] -= val[i] * v
			}
		} else {
			rws := spRow[spStart[id]:spStart[id+1]]
			val := spVal[spStart[id]:spStart[id+1]]
			val = val[:len(rws)]
			for i, t := range rws {
				if id > rowClear[t] {
					z[t] -= val[i] * v
				}
			}
		}
	}
	pcol := f.pcol
	for _, k := range steps {
		v := z[k]
		z[k] = 0
		if v != 0 {
			b[pcol[k]] = v
			out = append(out, pcol[k])
		}
	}
	h.list, h.sl = list, sl
	return out
}

// btranHyper is the hyper-sparse btranFT.
func (f *Factor) btranHyper(d []float64, nz []int, out []int) []int {
	ft := &f.ft
	h := &f.hs
	z := h.z
	// Positions to steps.
	sl := h.sl[:0]
	for _, c := range nz {
		v := d[c]
		d[c] = 0
		if v != 0 {
			k := f.posStep[c]
			z[k] = v
			sl = append(sl, k)
		}
	}
	// U^T: row k of U (static part unless the row was cleared, plus the
	// valid entries of the spike columns).
	utStart, utIdx, utVal := f.utStart, f.utIdx, f.utVal
	colCur, rowClear, invDiag := ft.colCur, ft.rowClear, ft.invDiag
	dynRow := ft.dynRow
	steps := h.dfs(sl, func(k int, a []int) []int {
		rc := rowClear[k]
		if rc < -1 {
			for _, t := range utIdx[utStart[k]:utStart[k+1]] {
				if colCur[t] == -1 {
					a = append(a, t)
				}
			}
		}
		for _, e := range dynRow[k] {
			if e.id > rc && colCur[e.k] == e.id {
				a = append(a, int(e.k))
			}
		}
		return a
	})
	for _, k := range steps {
		v := z[k]
		if v == 0 {
			continue
		}
		v *= invDiag[k]
		z[k] = v
		rc := rowClear[k]
		if rc < -1 {
			idx := utIdx[utStart[k]:utStart[k+1]]
			val := utVal[utStart[k]:utStart[k+1]]
			val = val[:len(idx)]
			for i, t := range idx {
				z[t] -= val[i] * v
			}
		}
		for _, e := range dynRow[k] {
			if e.id > rc && colCur[e.k] == e.id {
				z[e.k] -= e.v * v
			}
		}
	}
	// Back to rows.
	prow := f.prow
	g := h.next()
	list := h.list[:0]
	for _, k := range steps {
		v := z[k]
		z[k] = 0
		if v != 0 {
			r := prow[k]
			d[r] = v
			h.mark[r] = g
			list = append(list, r)
		}
	}
	// R^T: row etas in reverse order.
	for e := len(ft.rTarget) - 1; e >= 0; e-- {
		v := d[ft.rTarget[e]]
		if v == 0 {
			continue
		}
		idx := ft.rIdx[ft.rStart[e]:ft.rStart[e+1]]
		val := ft.rVal[ft.rStart[e]:ft.rStart[e+1]]
		val = val[:len(idx)]
		for i, k := range idx {
			d[k] -= val[i] * v
			if h.mark[k] != g {
				h.mark[k] = g
				list = append(list, k)
			}
		}
	}
	// L^T: row r scatters into the rows ltRow.
	ltStart, ltRow, ltVal := f.ltStart, f.ltRow, f.ltVal
	rows := h.dfs(list, func(r int, a []int) []int {
		return append(a, ltRow[ltStart[r]:ltStart[r+1]]...)
	})
	for _, r := range rows {
		v := d[r]
		if v == 0 {
			continue
		}
		idx := ltRow[ltStart[r]:ltStart[r+1]]
		val := ltVal[ltStart[r]:ltStart[r+1]]
		val = val[:len(idx)]
		for i, k := range idx {
			d[k] -= val[i] * v
		}
	}
	for _, r := range rows {
		if d[r] != 0 {
			out = append(out, r)
		}
	}
	h.list, h.sl = list, sl
	return out
}
