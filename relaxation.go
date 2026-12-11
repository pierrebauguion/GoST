package gost

import (
	"math"
	"time"

	"gost/internal/simplex"
)

// Relaxation is the continuous relaxation of a model, kept in memory
// between solves. Each Solve takes the changes made to the model since the
// previous one and starts from the previous optimal basis:
//
//   - new variables (AddVar, AddVarWithColumn) enter as nonbasic columns,
//     so the next Solve continues with the primal simplex from the
//     previous optimum (column generation);
//   - new constraints (AddConstr, AddRange) enter with a basic slack, so
//     the next Solve continues with the dual simplex (row generation,
//     cutting planes);
//   - changed bounds (SetBounds) and objective coefficients (SetObjCoef,
//     SetObjective, SetSense) are applied to the kept basis.
//
// Variable types are ignored (every variable is continuous) and there is
// no presolve, so duals and values are indexed like the model. This is the
// tool for a column- or row-generation loop driven by the caller (pricing
// with its own stopping rule, Lagrangian bounds, rounding between rounds),
// where calling Model.Solve at every round would start each LP from
// scratch. Use one Relaxation per model, from one goroutine.
type Relaxation struct {
	m *Model
	// TimeLimit limits each Solve (0 = none).
	TimeLimit time.Duration

	lp           *simplex.LP
	n, nr        int       // variables and constraints already in the LP
	cost, lo, up []float64 // cost (minimization sense) and bounds in the LP
	sign         float64   // +1 minimize, -1 maximize (sense of the LP costs)
	status       Status
	iters        int
	x, y, d      []float64 // values, duals and reduced costs of the last Solve
}

// NewRelaxation builds the continuous relaxation of the model as it is now.
// Variables and constraints added later are taken into account by Solve.
func (m *Model) NewRelaxation() *Relaxation {
	r := &Relaxation{m: m}
	p := m.toProblem()
	r.lp = simplex.New(p.NumCols, p.NumRows, p.Obj, p.Lo, p.Up, p.ColStart, p.RowIdx, p.Val, p.RowLo, p.RowUp)
	r.n, r.nr = p.NumCols, p.NumRows
	r.cost = append([]float64(nil), p.Obj...)
	r.lo = append([]float64(nil), p.Lo...)
	r.up = append([]float64(nil), p.Up...)
	r.sign = 1
	if m.sense == Maximize {
		r.sign = -1
	}
	return r
}

// sync loads into the LP what changed in the model since the last call.
func (r *Relaxation) sync() {
	m := r.m
	sign := 1.0
	if m.sense == Maximize {
		sign = -1
	}
	r.sign = sign
	// Costs and bounds of the variables already in the LP.
	for j := 0; j < r.n; j++ {
		v := m.vars[j]
		if c := sign * v.obj; c != r.cost[j] {
			r.lp.SetObjective(j, c)
			r.cost[j] = c
		}
		if v.lo != r.lo[j] || v.up != r.up[j] {
			r.lp.SetColBounds(j, v.lo, v.up)
			r.lo[j], r.up[j] = v.lo, v.up
		}
	}
	// New variables, with their coefficients in the rows already in the LP.
	// Those coefficients were appended to the rows after the last sync
	// (AddVarWithColumn), so they are at the end of each row.
	if n := len(m.vars); n > r.n {
		k := n - r.n
		cost := make([]float64, k)
		lb := make([]float64, k)
		ub := make([]float64, k)
		idx := make([][]int, k)
		val := make([][]float64, k)
		for j := r.n; j < n; j++ {
			v := m.vars[j]
			cost[j-r.n], lb[j-r.n], ub[j-r.n] = sign*v.obj, v.lo, v.up
		}
		for i := 0; i < r.nr; i++ {
			c := m.cons[i]
			t := len(c.idx)
			for t > 0 && c.idx[t-1] >= r.n {
				t--
			}
			for k := t; k < len(c.idx); k++ {
				j := c.idx[k] - r.n
				idx[j] = append(idx[j], i)
				val[j] = append(val[j], c.val[k])
			}
		}
		r.lp.AddCols(cost, lb, ub, idx, val)
		r.cost = append(r.cost, cost...)
		r.lo = append(r.lo, lb...)
		r.up = append(r.up, ub...)
		r.n = n
	}
	// New constraints (over any variable, all now in the LP).
	if nr := len(m.cons); nr > r.nr {
		k := nr - r.nr
		idx := make([][]int, k)
		val := make([][]float64, k)
		rl := make([]float64, k)
		ru := make([]float64, k)
		for i := r.nr; i < nr; i++ {
			c := m.cons[i]
			idx[i-r.nr] = append([]int(nil), c.idx...)
			val[i-r.nr] = append([]float64(nil), c.val...)
			rl[i-r.nr], ru[i-r.nr] = c.lo, c.up
		}
		r.lp.AddRows(idx, val, rl, ru)
		r.nr = nr
	}
}

// Solve loads the changes made to the model since the previous Solve and
// re-optimizes from the previous basis. It returns StatusOptimal,
// StatusInfeasible, StatusUnbounded, StatusTimeLimit or StatusNumerical.
func (r *Relaxation) Solve() Status {
	r.sync()
	if r.TimeLimit > 0 {
		r.lp.Deadline = time.Now().Add(r.TimeLimit)
	} else {
		r.lp.Deadline = time.Time{}
	}
	before := r.lp.TotalIter
	st := r.lp.Solve()
	r.iters = r.lp.TotalIter - before
	switch st {
	case simplex.Optimal:
		r.status = StatusOptimal
	case simplex.Infeasible:
		r.status = StatusInfeasible
	case simplex.Unbounded:
		r.status = StatusUnbounded
	case simplex.TimeLimit, simplex.IterLimit:
		r.status = StatusTimeLimit
	case simplex.Numerical:
		r.status = StatusNumerical
	default:
		r.status = StatusUnknown
	}
	r.x = make([]float64, r.n)
	r.lp.Primal(r.x)
	r.y = make([]float64, r.nr)
	for i := range r.y {
		r.y[i] = r.sign * r.lp.Dual(i)
	}
	r.d = make([]float64, r.n)
	for j := range r.d {
		r.d[j] = r.sign * r.lp.ReducedCost(j)
	}
	return r.status
}

// Status returns the status of the last Solve.
func (r *Relaxation) Status() Status { return r.status }

// Iterations returns the simplex iterations of the last Solve.
func (r *Relaxation) Iterations() int { return r.iters }

// Objective returns the objective value of the last Solve (model sense,
// with the objective offset).
func (r *Relaxation) Objective() float64 {
	return r.sign*r.lp.Objective() + r.m.objOffset
}

// Value returns the value of v in the last Solve (NaN if v was added after
// it).
func (r *Relaxation) Value(v Var) float64 {
	if v.idx >= len(r.x) {
		return math.NaN()
	}
	return r.x[v.idx]
}

// Values returns the values of all variables in the last Solve.
func (r *Relaxation) Values() []float64 { return append([]float64(nil), r.x...) }

// Dual returns the dual value of c in the last Solve, in the model sense:
// the reduced cost of a column is obj − Σ coef_i · Dual(c_i). NaN if c was
// added after it.
func (r *Relaxation) Dual(c Constr) float64 {
	if c.idx >= len(r.y) {
		return math.NaN()
	}
	return r.y[c.idx]
}

// Duals returns the duals of all constraints in the last Solve.
func (r *Relaxation) Duals() []float64 { return append([]float64(nil), r.y...) }

// ReducedCost returns the reduced cost of v in the last Solve (model
// sense); NaN if v was added after it.
func (r *Relaxation) ReducedCost(v Var) float64 {
	if v.idx >= len(r.d) {
		return math.NaN()
	}
	return r.d[v.idx]
}

// ColumnReducedCost returns obj − Σ coef · Dual for a candidate column,
// against the duals of the last Solve (pricing before adding it).
func (r *Relaxation) ColumnReducedCost(obj float64, col *Column) float64 {
	rc := obj
	for k, c := range col.Constrs {
		rc -= col.Coefs[k] * r.Dual(c)
	}
	return rc
}
