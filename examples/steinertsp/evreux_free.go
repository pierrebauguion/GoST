package main

// Free model of the Evreux warehouse: aisles are walked in both directions
// and a picker may turn back inside an aisle. The walk is a tour through
// the pick points themselves (aisle, position along the aisle) instead of
// whole aisles:
//
//   - two points of the same aisle are |Δposition| × aisle length apart;
//   - otherwise the picker walks to one end of the first aisle, through the
//     grid (where every aisle is a two-way shortcut) to one end of the
//     second aisle, then to the point: the distance is the minimum over the
//     four choices of ends.
//
// The optimal tour is a symmetric TSP on {cart zone} ∪ {distinct points}:
// Held–Karp up to hkMaxAisle points, otherwise a local search (2-opt and
// Or-opt) gives a start for a branch-and-cut on the edge formulation
// (degree 2 and subtour elimination constraints generated on demand).

import (
	"fmt"
	"math"
	"time"

	"gost"
)

// freeMode switches the evaluation to the free model (evreux-all free);
// freeDPort keeps the port distances for the floor plan.
var (
	freeMode  bool
	freeDPort [][]float64
)

// pickPoint is a pick position: aisle index and position t ∈ [0, 1] from
// the aisle start p of whAisle (pm: per mille from the start coordinates of
// the plan, as in the data file; -1 if unknown).
type pickPoint struct {
	aisle int
	t     float64
	pm    int
}

// label returns "code@pm" for the CSV.
func (p pickPoint) label(w *warehouse) string {
	if p.pm < 0 {
		return w.aisles[p.aisle].code
	}
	return fmt.Sprintf("%s@%d", w.aisles[p.aisle].code, p.pm)
}

// portLink is one way out of a point: the port (index into dPort, grid
// cell) and the walking distance from the point to it.
type portLink struct {
	k, cell int
	off     float64
}

// links returns the ways from a point to the ports of its aisle.
func (w *warehouse) links(p pickPoint) []portLink {
	a := w.aisles[p.aisle]
	if a.entry == a.exit {
		return []portLink{{2 * p.aisle, a.entry, 0}}
	}
	L := a.cost - 2*portOffset
	return []portLink{
		{2 * p.aisle, a.entry, portOffset + p.t*L},
		{2*p.aisle + 1, a.exit, portOffset + (1-p.t)*L},
	}
}

// pointDist is the walking distance between two points, with the ports
// used (ka, kb: the ports left from a and entered into b; -1, -1 when the
// picker stays inside the aisle).
func (w *warehouse) pointDist(a, b pickPoint, dPort [][]float64) (float64, int, int) {
	best, ka, kb := math.Inf(1), -1, -1
	if a.aisle == b.aisle {
		L := w.aisles[a.aisle].cost - 2*portOffset
		if w.aisles[a.aisle].entry == w.aisles[a.aisle].exit {
			L = 0
		}
		best = math.Abs(a.t-b.t) * L
	}
	for _, la := range w.links(a) {
		for _, lb := range w.links(b) {
			if d := la.off + dPort[la.k][lb.cell] + lb.off; d < best-1e-9 {
				best, ka, kb = d, la.k, lb.k
			}
		}
	}
	return best, ka, kb
}

// readPoints converts the visits of a record ("ai:pm" tokens kept in
// r.pos) into points. ok is false if an aisle has no coordinates.
func readPoints(w *warehouse, r pickRecord) ([]pickPoint, bool) {
	var pts []pickPoint
	for k, code := range r.visits {
		i, ok := w.index[code]
		if !ok {
			return nil, false
		}
		p := pickPoint{aisle: i, pm: -1}
		if k < len(r.pos) && r.pos[k] >= 0 {
			p.pm = r.pos[k]
			p.t = float64(r.pos[k]) / 1000
			if evreuxDirection[code] == -1 { // whAisle runs from the plan end to its start
				p.t = 1 - p.t
			}
		}
		pts = append(pts, p)
	}
	return pts, true
}

// evaluateFree computes the recorded and the optimal walks of one list in
// the free model.
func evaluateFree(w *warehouse, r pickRecord, dPort, dDepot [][]float64) listResult {
	res := listResult{rec: r, status: "ok"}
	seq, ok := readPoints(w, r)
	if !ok {
		res.status = "nocoord"
		return res
	}
	// Distinct points, in first-visit order.
	key := func(p pickPoint) [2]int { return [2]int{p.aisle, int(math.Round(p.t * 1000))} }
	pos := map[[2]int]int{}
	var nodes []pickPoint
	aisles := map[int]bool{}
	for _, p := range seq {
		if _, ok := pos[key(p)]; !ok {
			pos[key(p)] = len(nodes) + 1
			nodes = append(nodes, p)
		}
		aisles[p.aisle] = true
	}
	res.distinct = len(nodes)
	res.revisits = len(seq) - len(nodes)
	cnt := map[string]int{}
	for _, p := range nodes {
		cnt[w.aisles[p.aisle].zone]++
	}
	for z, k := range cnt {
		if k > cnt[res.zone] || (k == cnt[res.zone] && z < res.zone) {
			res.zone = z
		}
	}
	// Depot: the cart zone nearest to the first aisle (as in evaluate).
	a0 := w.aisles[seq[0].aisle]
	bd := math.Inf(1)
	for d, p := range w.depotXY {
		if dd := math.Hypot(p[0]-a0.px, p[1]-a0.py); dd < bd {
			bd, res.depot = dd, d
		}
	}
	// Distance matrix on {depot (0), points (1..k)}.
	k := len(nodes)
	c := make([][]float64, k+1)
	for u := range c {
		c[u] = make([]float64, k+1)
	}
	dep := w.depots[res.depot]
	for v := 1; v <= k; v++ {
		in, out := math.Inf(1), math.Inf(1)
		for _, l := range w.links(nodes[v-1]) {
			in = math.Min(in, dDepot[res.depot][l.cell]+l.off)
			out = math.Min(out, l.off+dPort[l.k][dep])
		}
		c[0][v], c[v][0] = in, out
		for u := 1; u <= k; u++ {
			if u != v {
				c[u][v], _, _ = w.pointDist(nodes[u-1], nodes[v-1], dPort)
			}
		}
	}
	for u := range c {
		for v := range c[u] {
			if math.IsInf(c[u][v], 1) {
				res.status = "unreachable"
				return res
			}
		}
	}
	walk := func(order []int) float64 {
		t, prev := 0.0, 0
		for _, v := range order {
			t += c[prev][v]
			prev = v
		}
		return t + c[prev][0]
	}
	var recOrder, first []int
	for _, p := range seq {
		recOrder = append(recOrder, pos[key(p)])
	}
	for v := 1; v <= k; v++ {
		first = append(first, v)
	}
	res.recorded, res.firstOrder = walk(recOrder), walk(first)
	res.recPts = seq

	t0 := time.Now()
	var order []int
	switch {
	case k == 1:
		res.method, order, res.optimal = "single", first, res.firstOrder
		res.bound = res.optimal
	case k <= hkMaxAisle:
		res.method = "hk"
		res.optimal, order = atspHeldKarp(c)
		res.bound = res.optimal
	default:
		res.method = "mip"
		start := localSearch(c, first)
		if alt := localSearch(c, nearestNeighbour(c)); walk(alt) < walk(start) {
			start = alt
		}
		if symmetric(c) {
			res.optimal, res.bound, order = stspMIP(c, start)
		} else {
			res.optimal, res.bound, order = atspMIP(c, start)
		}
		if l := walk(order); len(order) != k || math.Abs(l-res.optimal) > 1e-6 {
			res.optimal, order = walk(start), start // no better tour proven
		}
	}
	for _, v := range order {
		res.optPts = append(res.optPts, nodes[v-1])
		res.optOrder = append(res.optOrder, nodes[v-1].label(w))
	}
	res.solveTime = time.Since(t0)
	return res
}

// symmetric reports whether c is symmetric (up to 1e-6).
func symmetric(c [][]float64) bool {
	for i := range c {
		for j := i + 1; j < len(c); j++ {
			if math.Abs(c[i][j]-c[j][i]) > 1e-6 {
				return false
			}
		}
	}
	return true
}

// nearestNeighbour builds a tour from node 0 by always going to the
// nearest unvisited node.
func nearestNeighbour(c [][]float64) []int {
	n := len(c)
	seen := make([]bool, n)
	seen[0] = true
	var order []int
	for u := 0; len(order) < n-1; {
		best, bv := math.Inf(1), -1
		for v := 1; v < n; v++ {
			if !seen[v] && c[u][v] < best {
				best, bv = c[u][v], v
			}
		}
		seen[bv] = true
		order = append(order, bv)
		u = bv
	}
	return order
}

// localSearch improves a tour (order of the nodes 1..n-1, node 0 fixed at
// both ends) with Or-opt moves (segments of 1 to 3 nodes moved elsewhere,
// possibly reversed) and 2-opt moves until no move improves it. Lengths are
// recomputed in full, so it is correct for asymmetric costs too.
func localSearch(c [][]float64, order []int) []int {
	tour := append([]int{0}, order...)
	n := len(tour)
	length := func(t []int) float64 {
		s := 0.0
		for i := range t {
			s += c[t[i]][t[(i+1)%len(t)]]
		}
		return s
	}
	best := length(tour)
	for improved := true; improved; {
		improved = false
		// 2-opt: reverse tour[i..j].
		for i := 1; i < n-1 && !improved; i++ {
			for j := i + 1; j < n && !improved; j++ {
				cand := append([]int{}, tour...)
				for a, b := i, j; a < b; a, b = a+1, b-1 {
					cand[a], cand[b] = cand[b], cand[a]
				}
				if l := length(cand); l < best-1e-7 {
					tour, best, improved = cand, l, true
				}
			}
		}
		// Or-opt: move tour[i..i+s-1] after position p.
		for s := 1; s <= 3 && !improved; s++ {
			for i := 1; i+s <= n && !improved; i++ {
				seg := append([]int{}, tour[i:i+s]...)
				rest := append(append([]int{}, tour[:i]...), tour[i+s:]...)
				for p := 0; p < len(rest) && !improved; p++ {
					for _, rev := range []bool{false, true} {
						sg := seg
						if rev {
							sg = make([]int, s)
							for q := range seg {
								sg[q] = seg[s-1-q]
							}
						}
						cand := append(append(append([]int{}, rest[:p+1]...), sg...), rest[p+1:]...)
						if l := length(cand); l < best-1e-7 {
							tour, best, improved = cand, l, true
							break
						}
					}
				}
			}
		}
	}
	return tour[1:]
}

// stspMIP solves the symmetric TSP on c with GoST: one binary variable per
// edge {i, j}, degree 2 at every node, subtour elimination constraints
// Σ_{δ(S)} x ≥ 2 generated on demand (lazily on integer candidates, as
// user cuts from minimum cuts of fractional LP solutions). start is a
// feasible order (MIP start). Returns objective, bound and order.
func stspMIP(c [][]float64, start []int) (float64, float64, []int) {
	n := len(c)
	m := gost.NewModel("stsp")
	var edges []arc
	var x []gost.Var
	id := map[[2]int]int{}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			id[[2]int{i, j}] = len(edges)
			edges = append(edges, arc{i, j, c[i][j]})
			x = append(x, m.AddVar(0, 1, c[i][j], gost.Binary, fmt.Sprintf("x_%d_%d", i, j)))
		}
	}
	edge := func(i, j int) int {
		if i > j {
			i, j = j, i
		}
		return id[[2]int{i, j}]
	}
	for v := 0; v < n; v++ {
		e := gost.NewExpr()
		for u := 0; u < n; u++ {
			if u != v {
				e.Add(1, x[edge(u, v)])
			}
		}
		m.AddConstr(e, gost.Equal, 2, fmt.Sprintf("deg_%d", v))
	}
	cut := func(inS []bool) *gost.Expr {
		e := gost.NewExpr()
		for a, ar := range edges {
			if inS[ar.from] != inS[ar.to] {
				e.Add(1, x[a])
			}
		}
		return e
	}
	tour := append(append([]int{0}, start...), 0)
	startX := make([]float64, len(edges))
	for i := 0; i+1 < len(tour); i++ {
		startX[edge(tour[i], tour[i+1])] = 1
	}
	for a := range edges {
		m.SetStart(x[a], startX[a])
	}
	// separate adds the subtour constraints violated by the values val:
	// first the connected pieces of the support, then minimum cuts.
	separate := func(ctx *gost.ConstrContext, thr float64, minCuts bool) {
		val := func(a int) float64 { return ctx.Value(x[a]) }
		pieces := components(n, edges, val, thr)
		if len(pieces) > 1 {
			for _, piece := range pieces {
				inS := make([]bool, n)
				for _, v := range piece {
					inS[v] = true
				}
				ctx.AddConstr(cut(inS), gost.GreaterEq, 2, "subtour")
			}
			return
		}
		if !minCuts {
			return
		}
		// Support graph, both directions.
		var sup []arc
		var capa []float64
		for a, e := range edges {
			if v := val(a); v > 1e-6 {
				sup = append(sup, arc{e.from, e.to, 0}, arc{e.to, e.from, 0})
				capa = append(capa, v, v)
			}
		}
		added := 0
		covered := make([]bool, n) // nodes already on the far side of a cut found
		for t := 1; t < n && added < 20; t++ {
			if covered[t] {
				continue
			}
			if flow, inS := minCut(n, sup, capa, 0, t, 2); flow < 2-1e-6 {
				ctx.AddConstr(cut(inS), gost.GreaterEq, 2, "subtour-cut")
				added++
				for v := range inS {
					if !inS[v] {
						covered[v] = true
					}
				}
			}
		}
	}
	p := gost.DefaultParams()
	p.TimeLimit = mipLimit
	p.LazyConstraints = func(ctx *gost.ConstrContext) { separate(ctx, 0.5, false) }
	p.UserCuts = func(ctx *gost.ConstrContext) { separate(ctx, 1e-6, true) }
	res, err := m.Solve(p)
	if err != nil {
		panic(err)
	}
	// Follow the tour from node 0.
	adj := make([][]int, n)
	for a, e := range edges {
		if res.Value(x[a]) > 0.5 {
			adj[e.from] = append(adj[e.from], e.to)
			adj[e.to] = append(adj[e.to], e.from)
		}
	}
	var order []int
	prev, v := 0, -1
	if len(adj[0]) > 0 {
		v = adj[0][0]
	}
	for v > 0 && len(order) < n {
		order = append(order, v)
		next := -1
		for _, u := range adj[v] {
			if u != prev {
				next = u
				break
			}
		}
		prev, v = v, next
	}
	return res.Objective, res.Bound, order
}

// pointXY returns the coordinates of a point.
func (w *warehouse) pointXY(p pickPoint) (float64, float64) {
	a := w.aisles[p.aisle]
	return a.px + p.t*(a.qx-a.px), a.py + p.t*(a.qy-a.py)
}

// walkPointsFree rebuilds the geometry of a walk of the free model: from
// the depot to every point in order (inside the aisle, or out through the
// best ports and along a shortest grid path), then back to the depot.
func walkPointsFree(w *warehouse, depot int, pts []pickPoint, dPort [][]float64, cache map[int][]int32) [][2]float64 {
	x0, y0 := w.xy(w.depots[depot])
	out := [][2]float64{{x0, y0}}
	grid := func(from, to int) { // shortest path, cells after from up to to
		pred, ok := cache[from]
		if !ok {
			_, pred = w.dijkstraPred(from)
			cache[from] = pred
		}
		var path []int
		for c := to; c != from && c >= 0; c = int(pred[c]) {
			path = append(path, c)
		}
		for i := len(path) - 1; i >= 0; i-- {
			x, y := w.xy(path[i])
			out = append(out, [2]float64{x, y})
		}
	}
	// portXY is the end of the aisle next to port k (the port itself for
	// a point aisle).
	cellOf := func(k int) int {
		a := w.aisles[k/2]
		if k%2 == 0 {
			return a.entry
		}
		return a.exit
	}
	cur := -1 // -1: at the depot
	var curP pickPoint
	for _, p := range pts {
		px, py := w.pointXY(p)
		if cur < 0 {
			best, bl := math.Inf(1), portLink{}
			for _, l := range w.links(p) {
				if d := dPort[l.k][w.depots[depot]] + l.off; d < best { // symmetric grid
					best, bl = d, l
				}
			}
			grid(w.depots[depot], bl.cell)
		} else {
			_, ka, kb := w.pointDist(curP, p, dPort)
			if ka >= 0 {
				x, y := w.xy(cellOf(ka))
				out = append(out, [2]float64{x, y})
				grid(cellOf(ka), cellOf(kb))
			}
		}
		out = append(out, [2]float64{px, py})
		cur, curP = 1, p
	}
	if cur >= 0 {
		best, bl := math.Inf(1), portLink{}
		for _, l := range w.links(curP) {
			if d := l.off + dPort[l.k][w.depots[depot]]; d < best {
				best, bl = d, l
			}
		}
		x, y := w.xy(bl.cell)
		out = append(out, [2]float64{x, y})
		grid(bl.cell, w.depots[depot])
	}
	return simplifyPolyline(out)
}

// simplifyPolyline drops the points in the middle of straight runs.
func simplifyPolyline(pts [][2]float64) [][2]float64 {
	out := [][2]float64{pts[0]}
	for i := 1; i+1 < len(pts); i++ {
		p, q, r := out[len(out)-1], pts[i], pts[i+1]
		cross := (q[0]-p[0])*(r[1]-q[1]) - (q[1]-p[1])*(r[0]-q[0])
		dot := (q[0]-p[0])*(r[0]-q[0]) + (q[1]-p[1])*(r[1]-q[1])
		if math.Abs(cross) < 1e-9 && dot > 0 || (q == p) {
			continue
		}
		out = append(out, q)
	}
	return append(out, pts[len(pts)-1])
}

// polylineLength is the length of a polyline.
func polylineLength(pts [][2]float64) float64 {
	l := 0.0
	for i := 1; i < len(pts); i++ {
		l += math.Hypot(pts[i][0]-pts[i-1][0], pts[i][1]-pts[i-1][1])
	}
	return l
}
