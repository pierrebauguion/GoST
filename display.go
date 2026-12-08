package gost

// Display of a model and of its solution:
//
//   - Model.WriteLP / Model.String: the model in the LP file format (the
//     algebraic text format of CPLEX, also read by Gurobi, HiGHS, SCIP…);
//   - Model.Summary: sizes and coefficient ranges (a quick check of the
//     numerical scaling of a model);
//   - Model.WriteReport / Model.Report: the solution as aligned tables of
//     variables and constraints (value, bounds, slack, duals for LPs).

import (
	"bufio"
	"fmt"
	"io"
	"math"
	"os"
	"strconv"
	"strings"
)

// lpReserved are the keywords of the LP format that cannot be names.
var lpReserved = map[string]bool{
	"max": true, "maximize": true, "maximise": true, "maximum": true,
	"min": true, "minimize": true, "minimise": true, "minimum": true,
	"st": true, "s.t.": true, "st.": true, "subject": true, "such": true, "to": true, "that": true,
	"bound": true, "bounds": true, "free": true, "inf": true, "infinity": true,
	"bin": true, "binary": true, "binaries": true, "gen": true, "general": true, "generals": true,
	"int": true, "integer": true, "integers": true, "semi": true, "semis": true, "end": true,
}

// lpNames returns names valid in an LP file and unique: invalid characters
// become '_', names that could be read as a number or a keyword get a '_'
// in front, missing names become prefix+index, and duplicates get a
// "_index" suffix.
func lpNames(names []string, prefix string) []string {
	out := make([]string, len(names))
	seen := map[string]bool{}
	for i, s := range names {
		var b strings.Builder
		for _, r := range s {
			if r < 128 && (r >= 'a' && r <= 'z' || r >= 'A' && r <= 'Z' || r >= '0' && r <= '9' ||
				strings.ContainsRune("!\"#$%&()/,.;?@_`'{}|~", r)) {
				b.WriteRune(r)
			} else {
				b.WriteByte('_')
			}
		}
		n := b.String()
		switch {
		case n == "":
			n = prefix + strconv.Itoa(i)
		case n[0] >= '0' && n[0] <= '9' || n[0] == '.' ||
			(n[0] == 'e' || n[0] == 'E') && len(n) > 1 && (n[1] >= '0' && n[1] <= '9' || n[1] == 'e' || n[1] == 'E') ||
			lpReserved[strings.ToLower(n)]:
			n = "_" + n
		}
		if seen[n] {
			n += "_" + strconv.Itoa(i)
		}
		seen[n] = true
		out[i] = n
	}
	return out
}

// exact formats a number so that it reads back exactly (shortest form).
func exact(v float64) string {
	switch {
	case math.IsInf(v, 1):
		return "inf"
	case math.IsInf(v, -1):
		return "-inf"
	case v == math.Trunc(v) && math.Abs(v) < 1e15:
		return strconv.FormatInt(int64(v), 10)
	}
	return strconv.FormatFloat(v, 'g', -1, 64)
}

// human formats a number for reading: 7 significant digits, values
// within 1e-9 (relative) of an integer shown as that integer.
func human(v float64) string {
	if math.IsNaN(v) {
		return "-"
	}
	if r := math.Round(v); !math.IsInf(v, 0) && math.Abs(v-r) <= 1e-9*math.Max(1, math.Abs(v)) && math.Abs(r) < 1e15 {
		if r == 0 {
			return "0" // no "-0"
		}
		return strconv.FormatInt(int64(r), 10)
	}
	if math.IsInf(v, 0) {
		return exact(v)
	}
	return strconv.FormatFloat(v, 'g', 7, 64)
}

// lpWriter writes LP lines, wrapped after about 100 characters (readers
// accept up to 255) without separating a coefficient from its variable.
type lpWriter struct {
	w    *bufio.Writer
	line int // length of the current line
}

func (lw *lpWriter) word(s string) {
	if lw.line+1+len(s) > 100 && lw.line > 3 {
		lw.w.WriteString("\n   ")
		lw.line = 3
	}
	lw.w.WriteByte(' ')
	lw.w.WriteString(s)
	lw.line += 1 + len(s)
}

func (lw *lpWriter) start(s string) {
	lw.w.WriteString(s)
	lw.line = len(s)
}

func (lw *lpWriter) end() {
	lw.w.WriteByte('\n')
	lw.line = 0
}

// terms writes Σ c_k x_k ("3 x - y + 0.5 z").
func (lw *lpWriter) terms(idx []int, val []float64, names []string) {
	for k, j := range idx {
		c := val[k]
		sign := "+"
		if c < 0 || (c == 0 && math.Signbit(c)) {
			sign, c = "-", -c
		}
		if k == 0 && sign == "+" {
			sign = ""
		}
		t := names[j]
		if c != 1 {
			t = exact(c) + " " + t
		}
		if sign != "" {
			t = sign + " " + t
		}
		lw.word(t)
	}
}

// WriteLP writes the model in the LP file format. Variable bounds 0 ≤ x
// < ∞ (and 0 ≤ x ≤ 1 for binaries) are the defaults and are not written,
// except for variables that appear nowhere else (written "x >= 0" so that
// they exist). A ranged row lo ≤ expr ≤ up (no LP syntax for it is read by
// every solver) becomes two rows, name_lo (>= lo) and name_up (<= up);
// free rows (no finite side) are written "expr >= -1e+30".
func (m *Model) WriteLP(w io.Writer) error {
	bw := bufio.NewWriter(w)
	lw := &lpWriter{w: bw}
	vn := make([]string, len(m.vars))
	for j, v := range m.vars {
		vn[j] = v.name
	}
	cn := make([]string, len(m.cons))
	for i, c := range m.cons {
		cn[i] = c.name
	}
	vn, cn = lpNames(vn, "x"), lpNames(cn, "c")

	fmt.Fprintf(bw, "\\ Model %s\n", m.Name)
	fmt.Fprintf(bw, "\\ %s\n", m.sizes())
	if m.sense == Maximize {
		bw.WriteString("Maximize\n")
	} else {
		bw.WriteString("Minimize\n")
	}
	var idx []int
	var val []float64
	for j, v := range m.vars {
		if v.obj != 0 {
			idx, val = append(idx, j), append(val, v.obj)
		}
	}
	lw.start(" obj:")
	lw.terms(idx, val, vn)
	if m.objOffset != 0 || len(idx) == 0 {
		if len(idx) > 0 && m.objOffset >= 0 {
			lw.word("+")
		}
		lw.word(exact(m.objOffset))
	}
	lw.end()

	bw.WriteString("Subject To\n")
	row := func(name string, c constraint, sense string, rhs float64) {
		lw.start(" " + name + ":")
		if len(c.idx) == 0 { // empty row: the LP format needs a variable
			lw.terms([]int{0}, []float64{0}, vn)
		} else {
			lw.terms(c.idx, c.val, vn)
		}
		lw.word(sense + " " + exact(rhs))
		lw.end()
	}
	for i, c := range m.cons {
		if len(m.vars) == 0 {
			break
		}
		switch {
		case c.lo == c.up:
			row(cn[i], c, "=", c.up)
		case !math.IsInf(c.lo, -1) && !math.IsInf(c.up, 1):
			// Ranged row: no LP syntax is read by every solver, so two rows.
			row(cn[i]+"_lo", c, ">=", c.lo)
			row(cn[i]+"_up", c, "<=", c.up)
		case !math.IsInf(c.up, 1):
			row(cn[i], c, "<=", c.up)
		case !math.IsInf(c.lo, -1):
			row(cn[i], c, ">=", c.lo)
		default:
			row(cn[i], c, ">=", -1e30)
		}
	}

	used := make([]bool, len(m.vars))
	for j, v := range m.vars {
		used[j] = v.obj != 0
	}
	for _, c := range m.cons {
		for _, j := range c.idx {
			used[j] = true
		}
		if len(c.idx) == 0 && len(m.vars) > 0 {
			used[0] = true // written as 0 x_0
		}
	}
	var bins, gens []string
	wroteBounds := false
	bound := func(s string) {
		if !wroteBounds {
			bw.WriteString("Bounds\n")
			wroteBounds = true
		}
		bw.WriteString(" " + s + "\n")
	}
	for j, v := range m.vars {
		n := vn[j]
		switch v.typ {
		case Binary:
			bins = append(bins, n)
			if v.lo == 0 && v.up == 1 {
				continue
			}
		case Integer:
			gens = append(gens, n)
		}
		lo, up := v.lo, v.up
		switch {
		case lo == 0 && math.IsInf(up, 1):
			if !used[j] && v.typ != Binary {
				bound(n + " >= 0")
			}
		case math.IsInf(lo, -1) && math.IsInf(up, 1):
			bound(n + " free")
		case lo == up:
			bound(n + " = " + exact(lo))
		case math.IsInf(up, 1):
			bound(n + " >= " + exact(lo))
		default:
			bound(exact(lo) + " <= " + n + " <= " + exact(up))
		}
	}
	for _, sec := range []struct {
		title string
		names []string
	}{{"Binaries", bins}, {"Generals", gens}} {
		if len(sec.names) == 0 {
			continue
		}
		bw.WriteString(sec.title + "\n")
		lw.start("")
		for _, n := range sec.names {
			lw.word(n)
		}
		lw.end()
	}
	bw.WriteString("End\n")
	return bw.Flush()
}

// WriteLPFile writes the model to a file in the LP format.
func (m *Model) WriteLPFile(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := m.WriteLP(f); err != nil {
		f.Close()
		return err
	}
	return f.Close()
}

// String returns the model in the LP format.
func (m *Model) String() string {
	var b strings.Builder
	m.WriteLP(&b)
	return b.String()
}

// sizes is the one-line description of the model dimensions.
func (m *Model) sizes() string {
	var nb, ni, nc, nnz int
	for _, v := range m.vars {
		switch v.typ {
		case Binary:
			nb++
		case Integer:
			ni++
		default:
			nc++
		}
	}
	var le, ge, eq, rg, fr int
	for _, c := range m.cons {
		nnz += len(c.idx)
		switch lo, up := c.lo, c.up; {
		case lo == up:
			eq++
		case !math.IsInf(lo, -1) && !math.IsInf(up, 1):
			rg++
		case !math.IsInf(up, 1):
			le++
		case !math.IsInf(lo, -1):
			ge++
		default:
			fr++
		}
	}
	s := fmt.Sprintf("%d variables (%d binary, %d integer, %d continuous), %d constraints (%d <=, %d >=, %d =, %d ranged",
		len(m.vars), nb, ni, nc, len(m.cons), le, ge, eq, rg)
	if fr > 0 {
		s += fmt.Sprintf(", %d free", fr)
	}
	return s + fmt.Sprintf("), %d nonzeros", nnz)
}

// Summary describes the model: sense, sizes, and the ranges of the
// absolute values of the nonzero coefficients (matrix, objective, finite
// bounds, finite right-hand sides). Ranges wider than about 1e6–1e8 are a
// sign of a badly scaled model.
func (m *Model) Summary() string {
	type rng struct{ lo, hi float64 }
	add := func(r *rng, v float64) {
		if v = math.Abs(v); v != 0 && !math.IsInf(v, 0) {
			r.lo, r.hi = math.Min(r.lo, v), math.Max(r.hi, v)
		}
	}
	mat, obj, bnd, rhs := rng{Inf, 0}, rng{Inf, 0}, rng{Inf, 0}, rng{Inf, 0}
	for _, v := range m.vars {
		add(&obj, v.obj)
		add(&bnd, v.lo)
		add(&bnd, v.up)
	}
	for _, c := range m.cons {
		for _, a := range c.val {
			add(&mat, a)
		}
		add(&rhs, c.lo)
		add(&rhs, c.up)
	}
	show := func(r rng) string {
		if r.hi == 0 {
			return "none"
		}
		return fmt.Sprintf("[%.3g, %.3g]", r.lo, r.hi)
	}
	sense := "minimize"
	if m.sense == Maximize {
		sense = "maximize"
	}
	return fmt.Sprintf("Model %s: %s, %s\n  coefficient ranges: matrix %s, objective %s, bounds %s, rhs %s\n",
		m.Name, sense, m.sizes(), show(mat), show(obj), show(bnd), show(rhs))
}

// ReportOptions controls WriteReport.
type ReportOptions struct {
	AllVars  bool // also list the variables at 0 (default: nonzero only)
	MaxLines int  // maximum lines per table (0: 200, < 0: no limit)
}

// table writes rows of cells with aligned columns: the first column
// left-aligned, the others right-aligned.
func table(w *bufio.Writer, head []string, rows [][]string, more int) {
	width := make([]int, len(head))
	for _, r := range append([][]string{head}, rows...) {
		for k, c := range r {
			width[k] = max(width[k], len(c))
		}
	}
	line := func(r []string) {
		var b strings.Builder
		b.WriteString("  ")
		for k, c := range r {
			if k == 0 {
				fmt.Fprintf(&b, "%-*s", width[k], c)
			} else {
				fmt.Fprintf(&b, "  %*s", width[k], c)
			}
		}
		w.WriteString(strings.TrimRight(b.String(), " "))
		w.WriteByte('\n')
	}
	line(head)
	for _, r := range rows {
		line(r)
	}
	if more > 0 {
		fmt.Fprintf(w, "  ... %d more\n", more)
	}
}

// WriteReport writes the solution of r (a result of m.Solve): status and
// objective, then the variables (value, bounds, objective coefficient,
// reduced cost for pure LPs) and the constraints (activity, sides, slack,
// dual for pure LPs; "*" marks the binding ones).
func (m *Model) WriteReport(w io.Writer, r *Result, opt ReportOptions) error {
	bw := bufio.NewWriter(w)
	limit := opt.MaxLines
	if limit == 0 {
		limit = 200
	}
	fmt.Fprintf(bw, "Model %s: %s", m.Name, r.Status)
	if r.HasSolution() {
		fmt.Fprintf(bw, ", objective %s", human(r.Objective))
		if r.Bound != r.Objective && !math.IsNaN(r.Bound) && !math.IsInf(r.Bound, 0) {
			fmt.Fprintf(bw, " (bound %s, gap %.2g %%)", human(r.Bound), 100*r.Gap)
		}
	}
	fmt.Fprintf(bw, ", %d nodes, %d LP iterations, %v\n", r.Nodes, r.LPIters, r.Time.Round(1e6))
	if !r.HasSolution() {
		return bw.Flush()
	}
	lp := len(r.duals) == len(m.cons) && len(r.redCosts) == len(m.vars) && len(m.cons)+len(m.vars) > 0
	typ := map[VarType]string{Continuous: "C", Integer: "I", Binary: "B"}

	// Variables.
	head := []string{"variable", "type", "value", "lower", "upper", "obj"}
	if lp {
		head = append(head, "reduced cost")
	}
	var rows [][]string
	shown, more := 0, 0
	for j, v := range m.vars {
		x := r.x[j]
		if !opt.AllVars && human(x) == "0" {
			continue
		}
		shown++
		if limit > 0 && len(rows) >= limit {
			more++
			continue
		}
		row := []string{v.name, typ[v.typ], human(x), human(v.lo), human(v.up), human(v.obj)}
		if lp {
			row = append(row, human(r.redCosts[j]))
		}
		rows = append(rows, row)
	}
	which := "nonzero"
	if opt.AllVars {
		which = "listed"
	}
	fmt.Fprintf(bw, "\nVariables: %d of %d %s\n", shown, len(m.vars), which)
	table(bw, head, rows, more)

	// Constraints.
	head = []string{"constraint", "activity", "lower", "upper", "slack", ""}
	if lp {
		head = append(head, "dual")
	}
	rows, more = nil, 0
	binding := 0
	for i, c := range m.cons {
		act := 0.0
		for k, j := range c.idx {
			act += c.val[k] * r.x[j]
		}
		slack := math.Min(c.up-act, act-c.lo)
		mark := ""
		if tol := 1e-6 * (1 + math.Abs(act)); slack <= tol {
			mark = "*"
			binding++
		}
		if limit > 0 && len(rows) >= limit {
			more++
			continue
		}
		row := []string{c.name, human(act), human(c.lo), human(c.up), human(math.Max(slack, 0)), mark}
		if lp {
			row = append(row, human(r.duals[i]))
		}
		rows = append(rows, row)
	}
	fmt.Fprintf(bw, "\nConstraints: %d (%d binding, marked *)\n", len(m.cons), binding)
	table(bw, head, rows, more)
	return bw.Flush()
}

// Report returns the text of WriteReport with the default options.
func (m *Model) Report(r *Result) string {
	var b strings.Builder
	m.WriteReport(&b, r, ReportOptions{})
	return b.String()
}
