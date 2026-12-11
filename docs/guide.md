# GoST user guide

This guide covers everything GoST exposes to its users: building a model, solving it and reading the results, files, starting solutions, and constraint and column generation. Each section points to programs in [`examples/`](../examples/README.md), which run from the repository root.

GoST is written in pure Go (Go 1.24) with no external dependency. The module is named `gost`: to use it from another module, require it and point a `replace` directive at your copy of the repository (`require gost v0.0.0`, then `replace gost => ../GoST`).

| Package | Purpose |
|---|---|
| `gost` | modelling and solving API |
| `gost/mps` | reading and writing MPS files |
| `cmd/gost` | command line to solve an MPS file |

## 1. A first model

A workshop makes chairs (€30 margin) and tables (€50). A chair takes 2 machine hours and 3 labour hours, a table 5 and 2; 40 machine hours and 36 labour hours are available.

```go
package main

import (
	"fmt"

	"gost"
)

func main() {
	m := gost.NewModel("production")
	chairs := m.AddVar(0, gost.Inf, 0, gost.Integer, "chairs")
	tables := m.AddVar(0, gost.Inf, 0, gost.Integer, "tables")
	m.AddConstr(gost.NewExpr().Add(2, chairs).Add(5, tables), gost.LessEq, 40, "machine")
	m.AddConstr(gost.NewExpr().Add(3, chairs).Add(2, tables), gost.LessEq, 36, "labour")
	m.SetObjective(gost.NewExpr().Add(30, chairs).Add(50, tables), gost.Maximize)

	res, err := m.Solve(gost.DefaultParams())
	if err != nil {
		panic(err)
	}
	fmt.Println(res.Status, res.Objective, res.Value(chairs), res.Value(tables)) // optimal 470 9 4
}
```

The steps are always the same: create the model (`NewModel`), add variables (`AddVar`) and constraints (`AddConstr`), set the objective (`SetObjective`), solve (`Solve`) and read the result (`res.Value`). Full example: `go run ./examples/production`.

## 2. Building a model

### Variables

```go
x := m.AddVar(lo, up, obj, typ, "name")
```

- `lo`, `up`: bounds; `gost.Inf` and `-gost.Inf` for infinity. A free variable is `m.AddVar(-gost.Inf, gost.Inf, 0, gost.Continuous, "z")`.
- `obj`: objective coefficient (it can also be set later with `SetObjective` or `SetObjCoef`).
- `typ`: `gost.Continuous`, `gost.Integer` or `gost.Binary`. For `Binary`, the bounds are intersected with [0, 1].
- The name is used in files (LP, MPS, solutions) and reports; it may be empty.

`AddVar` returns a `gost.Var`, a lightweight handle (the column index, `x.Index()`) that can be stored by the thousand in slices or maps.

### Expressions and constraints

A `gost.Expr` is a sum Σ coef · variable plus a constant:

```go
e := gost.NewExpr().Add(3, x).Add(-1, y).AddConst(2) // 3x − y + 2
```

Its fields `Vars`, `Coefs` and `Constant` are public, and expressions are usually built in a loop:

```go
sum := gost.NewExpr()
for _, v := range items {
	sum.Add(weight[v], x[v])
}
m.AddConstr(sum, gost.LessEq, capacity, "capacity")
```

| Method | Constraint |
|---|---|
| `m.AddConstr(e, gost.LessEq, b, name)` | e ≤ b |
| `m.AddConstr(e, gost.GreaterEq, b, name)` | e ≥ b |
| `m.AddConstr(e, gost.Equal, b, name)` | e = b |
| `m.AddRange(e, lo, up, name)` | lo ≤ e ≤ up |

The expression's constant moves to the right-hand side, and a variable that appears several times is merged (`x + 2x` becomes `3x`). A constraint can be created empty (`gost.NewExpr()`) and filled later column by column (section 7). `AddConstr` returns a `gost.Constr`, used to read a dual or to add a column.

### Objective

```go
m.SetObjective(gost.NewExpr().Add(30, a).Add(50, b).AddConst(100), gost.Maximize)
```

`SetObjective` replaces every objective coefficient; the expression's constant becomes the objective offset (`SetObjOffset` / `ObjOffset`). Coefficients can also be set one by one (`SetObjCoef`) and the sense alone (`SetSense(gost.Minimize)` or `gost.Maximize`, `GetSense`). The default sense is minimization.

### Changing and inspecting a model

| Method | Effect |
|---|---|
| `SetBounds(v, lo, up)` | changes the bounds (fix a variable with `lo = up`) |
| `SetVarType(v, t)` | changes the type (relax an integer model, or the reverse) |
| `SetObjCoef(v, c)` | changes an objective coefficient |
| `NumVars()`, `NumConstrs()` | sizes |
| `VarInfo(v)` | name, bounds, cost and type of a variable |
| `ConstrInfo(c)` | name, sides, variables and coefficients of a constraint |
| `VarByIndex(j)`, `ConstrByIndex(i)` | handle from an index |

A model can be changed and solved again: each `Solve` works on the model as it is at that moment.

## 3. Solving and reading the result

### Parameters

`gost.DefaultParams()` returns the default settings; change the fields you need:

```go
p := gost.DefaultParams()
p.TimeLimit = 60 * time.Second
p.RelGap = 1e-6
p.Log = os.Stdout // solver log (nil = silent)
res, err := m.Solve(p)
```

| Field | Default | Purpose |
|---|---|---|
| `TimeLimit` | 0 (none) | time limit |
| `NodeLimit` | 0 (none) | limit on branch-and-bound nodes |
| `RelGap` | 1e-4 | relative gap between solution and bound at which to stop |
| `AbsGap` | 1e-6 | absolute gap at which to stop |
| `IntTol` | 1e-6 | integrality tolerance |
| `FeasTol` | 1e-6 | constraint feasibility tolerance |
| `Presolve` | `true` | presolve (model reductions before solving) |
| `Cuts` | `true` | cutting planes (Gomory, MIR, covers…) |
| `CutRounds` | internal default | rounds of cuts at the root |
| `Heuristics` | `true` | primal heuristics (dives, feasibility pump, RINS, RENS…) |
| `StrongBranchCands`, `StrongBranchIters` | internal defaults | strong branching: candidates (0 disables it) and iterations per candidate |
| `Reliability` | internal default | pseudocost reliability threshold |
| `Log` | `nil` | `io.Writer` receiving a CPLEX-style log |
| `LazyConstraints`, `UserCuts`, `Pricing` | `nil` | callbacks (sections 6 and 7) |
| `DebugSolution` | `nil` | development aid: a known solution; the solver reports any cut or reduction that removes it |

Two pitfalls:

- Always start from `DefaultParams()`. The zero value `gost.Params{}` disables presolve, cuts and heuristics.
- For `RelGap`, `AbsGap`, `IntTol` and `FeasTol`, 0 means "default", not zero. To require exact optimality, give a very small value (`p.RelGap = 1e-12`).

### Result

`Solve` returns a `*gost.Result`:

| Field or method | Content |
|---|---|
| `Status` | `StatusOptimal`, `StatusInfeasible`, `StatusUnbounded`, `StatusTimeLimit`, `StatusNodeLimit`, `StatusNumerical` or `StatusUnknown` (`res.Status.String()` to print it) |
| `HasSolution()` | true if a feasible solution is available (also at a limit) |
| `Value(v)`, `Values()` | value of one variable, or all, in the best solution (NaN if none) |
| `Objective` | objective of the best solution, in the model's sense, offset included |
| `Bound` | best proven bound (≥ the optimum when maximizing, ≤ when minimizing) |
| `Gap` | relative gap between `Objective` and `Bound` |
| `RootBound` | bound at the end of the root node, after cuts |
| `Nodes`, `LPIters`, `Cuts`, `Time` | solve statistics |
| `BoundViolation`, `RowViolation`, `IntViolation` | accuracy of the solution, checked on the original model: largest relative violation of a bound or a constraint, largest distance of an integer variable to an integer |
| `Dual(c)`, `ReducedCost(v)` | duals and reduced costs, for continuous models only (NaN otherwise) |
| `StartStatus`, `StartInfo` | what happened to the starting solution (section 5) |

A solution found at a limit is usable: `Status` is `StatusTimeLimit`, `HasSolution()` is true, and `Gap` says how far from the optimum it can be at most.

### Linear programs: duals and reduced costs

When every variable is continuous, `Solve` solves a linear program and returns its duals, in the model's sense: the reduced cost of a variable is `obj_j − Σ_i a_ij · Dual(c_i)`.

```go
res, _ := m.Solve(gost.DefaultParams())
fmt.Println("price of a machine hour:", res.Dual(machine))
fmt.Println("reduced cost of tables: ", res.ReducedCost(tables))
```

For an integer model, two ways to get dual information:

- relax the model (`SetVarType(v, gost.Continuous)` on the integer variables), then call `Solve`;
- `m.SolveRelaxation()`, which solves the continuous relaxation directly with the simplex method, without presolve, and returns an `LPResult` (status, objective, solution `X`, iterations, time). It takes an optional time limit: `m.SolveRelaxation(10 * time.Second)`.

Example: `go run ./examples/knapsack2d` prints the dual prices of a minute and a litre.

### Incremental relaxation: re-solving without starting over

`Solve` and `SolveRelaxation` build the problem at each call. To solve a sequence of neighbouring LPs (the same model with a few more columns or rows, or changed bounds and costs), `m.NewRelaxation()` keeps the LP in memory, and each of its `Solve` calls starts from the previous optimal basis:

```go
rel := m.NewRelaxation()
for {
	if rel.Solve() != gost.StatusOptimal {
		break
	}
	col, ok := price(rel) // subproblem on rel.Dual(c)
	if !ok {
		break
	}
	m.AddVarWithColumn(0, gost.Inf, cost, gost.Continuous, "col", col)
}
fmt.Println(rel.Objective(), rel.Iterations())
```

At each `rel.Solve()`, the relaxation takes what changed in the model since the previous call, then re-optimizes:

| Change in the model | What the relaxation does |
|---|---|
| `AddVar`, `AddVarWithColumn` | the column enters nonbasic; the simplex continues from the previous optimum |
| `AddConstr`, `AddRange` | the row enters with its slack basic; the dual simplex continues from the previous optimum |
| `SetBounds`, `SetObjCoef`, `SetObjective`, `SetSense` | the previous basis is kept and repaired |

| Method | Result |
|---|---|
| `Solve()` | status (`StatusOptimal`, `StatusInfeasible`, `StatusUnbounded`, `StatusTimeLimit`, `StatusNumerical`) |
| `Objective()`, `Value(v)`, `Values()` | objective (model sense, offset included) and solution |
| `Dual(c)`, `Duals()`, `ReducedCost(v)` | duals and reduced costs, same conventions as `Result` |
| `ColumnReducedCost(obj, col)` | reduced cost of a candidate column, before adding it |
| `Iterations()`, `Status()` | iterations and status of the last `Solve` |
| field `TimeLimit` | time limit of each `Solve` |

Variable types are ignored (everything is continuous) and there is no presolve, so indices stay those of the model. Use one relaxation per model, from a single goroutine.

Approximate gains over calling `Solve` at every round (`GOST_RELAXBENCH=1 go test -run TestRelaxationGain -v ./tests/bench`, same instances and same added columns or rows in both runs):

| Loop | Simplex iterations | LP time | Total time |
|---|---|---|---|
| Cutting stock, 50 to 200 widths, one column per round (180 to 770 rounds) | ÷ 18 to 21 | ÷ 7 to 13 | ÷ 1.4 to 2.4 (the knapsack pricing then dominates) |
| Row generation, 100 to 400 variables, 20 rows per round (12 to 23 rounds) | ÷ 3.6 to 4.8 | ÷ 3.9 to 5 | ÷ 3.6 to 4.6 |
| `examples/asrs`, 45 000 to 89 000 columns, 5 000 to 6 400 per round (5 to 8 rounds) | ÷ 1.9 to 2.7 | ÷ 1.2 to 2 | ÷ 1.1 to 1.7 |

The gain is largest when each round changes the LP little: few columns or rows per round, many rounds. With thousands of columns per round, as in `asrs`, the re-optimization does more work and the LU factorization of the basis takes a larger share of the time.

## 4. Files, display and command line

### MPS

```go
import "gost/mps"

m, err := mps.ReadFile("model.mps.gz") // free or fixed format, .gz accepted
f, _ := os.Create("copy.mps")
err = mps.Write(f, m)                  // free format
```

`mps.Read(r io.Reader)` reads from any stream. Integer variables with no upper bound get the bounds [0, ∞), not [0, 1] as in an old convention of the format.

### LP format and display

| Method | Result |
|---|---|
| `m.WriteLPFile("model.lp")`, `m.WriteLP(w)`, `m.String()` | the model in CPLEX's LP format, also read by Gurobi, HiGHS, SCIP… (to check a model or solve it with another solver) |
| `m.Summary()` | sense, sizes and coefficient ranges (matrix, objective, bounds, right-hand sides); ranges wider than 1e6 to 1e8 point to a badly scaled model |
| `m.Report(res)`, `m.WriteReport(w, res, gost.ReportOptions{AllVars: true, MaxLines: -1})` | aligned tables of the solution: variables (value, bounds, cost, reduced cost for an LP) and constraints (activity, sides, slack, dual for an LP; `*` marks binding constraints) |

In the LP format, invalid names are fixed and made unique, and a ranged constraint becomes two rows, `name_lo` and `name_up`. GoST writes the LP format but does not read it.

### Command line

```
go run ./cmd/gost [options] model.mps[.gz]
```

| Option | Purpose |
|---|---|
| `-time 60s` | time limit |
| `-gap 1e-6` | relative gap (default 1e-4) |
| `-nodes N` | node limit |
| `-nopresolve`, `-nocuts`, `-noheur` | disable presolve, cuts, heuristics |
| `-cutrounds N`, `-sb N`, `-rel N` | rounds of cuts, strong branching candidates, reliability threshold |
| `-start file` | starting solution (`name value` lines, or one value per line in column order) |
| `-writesol file` | writes the best solution (readable by `-start`) |
| `-writelp file` | writes the model in LP format before solving |
| `-report` | prints the model summary and the solution report |
| `-debugsol file` | known solution, to detect an invalid cut or reduction |
| `-q` | quiet |

## 5. Starting solution (MIP start)

A known solution (yesterday's plan, a business heuristic) helps the search: it gives a feasible solution at once and lets the tree be pruned earlier. It never changes the final result, only the speed.

```go
for _, v := range opened {
	m.SetStart(v, 1)
}
res, _ := m.Solve(gost.DefaultParams())
fmt.Println(res.StartStatus, res.StartInfo)
```

- **Complete and feasible:** it becomes the first incumbent (`StartAccepted`).
- **Partial or infeasible:** the integer variables given are fixed to their rounded values and the rest is completed by a small sub-problem; if that fails, GoST looks for the nearest feasible solution (`StartRepaired`). Otherwise `StartRejected`, with the reason in `StartInfo`.
- `SetStartValues(x)` gives a whole solution at once (NaN = not given); `ClearStart()` removes it.
- `m.ReadStart(text)` reads `name value` lines (or one value per line); `m.WriteSolution(res)` writes a solution in that format. An interrupted solve can thus be resumed from its best solution.
- Lazy constraints (section 6) are checked on the starting solution too.

Example: `go run ./examples/mipstart` (complete start accepted, partial start completed, infeasible start repaired).

## 6. Constraint generation: lazy constraints and cuts

Some constraint families are too large to write in advance: the subtour elimination constraints of a routing problem number 2^n. GoST adds them only when they are violated, through two callbacks set in `Params`.

### Lazy constraints

`LazyConstraints` is called with every integer candidate solution that satisfies the constraints known so far (and, for a continuous model, with every LP optimum). If the callback adds constraints, the candidate is rejected and the constraints join the model for the rest of the solve.

```go
p := gost.DefaultParams()
p.LazyConstraints = func(ctx *gost.ConstrContext) {
	for _, tour := range subtours(ctx.Values()) { // subtours of the candidate
		e := gost.NewExpr()
		for _, arc := range inside(tour) {
			e.Add(1, x[arc])
		}
		ctx.AddConstr(e, gost.LessEq, float64(len(tour)-1), "subtour")
	}
}
```

The callback must add at least one constraint violated by every unacceptable candidate: a candidate for which it adds nothing is accepted as a solution.

### User cuts

`UserCuts` is called with the fractional LP solutions, at the root and in the tree. The constraints it adds must be valid for every integer solution: they tighten the relaxation without removing anything. Typical uses are strong problem-specific inequalities (flow cuts, the (l,S) inequalities of lot sizing).

`ConstrContext` provides `Value(v)`, `Values()`, `Depth()` (node depth, 0 at the root), `Node()` (nodes processed), `AddConstr` and `AddRange`.

Examples: `go run ./examples/lazy`, `go run ./examples/tsp` (lazy subtours and cuts), `go run ./examples/steinertsp` (lazy connectivity and max-flow cuts), `go run ./examples/lotsizing` ((l,S) inequalities as cuts).

## 7. Column generation

### Column-wise modelling

In a master problem (cutting patterns, routes, assignments), the constraints are created first, often empty, then each variable with its coefficients in them:

```go
dem := make([]gost.Constr, len(widths))
for i := range widths {
	dem[i] = m.AddConstr(gost.NewExpr(), gost.GreaterEq, demand[i], "")
}
col := gost.NewColumn().Add(3, dem[0]).Add(1, dem[2])     // width 0 three times, width 2 once
z := m.AddVarWithColumn(0, gost.Inf, 1, gost.Continuous, "pattern", col)
```

### The pricing callback

`Pricing` is called after each LP solve. It reads the duals, solves its subproblem and adds the columns with an attractive reduced cost (negative when minimizing, positive when maximizing). The LP is then solved again from the previous basis, until the callback adds nothing.

```go
p := gost.DefaultParams()
p.Pricing = func(ctx *gost.PricingContext) {
	y := make([]float64, len(dem))
	for i, c := range dem {
		y[i] = ctx.Dual(c)
	}
	pat := bestPattern(y) // subproblem: knapsack on the duals
	col := gost.NewColumn()
	for i, a := range pat {
		if a > 0 {
			col.Add(float64(a), dem[i])
		}
	}
	if ctx.ReducedCost(1, col) < -1e-9 { // 1 − Σ a_i·y_i
		ctx.AddVar(0, gost.Inf, 1, gost.Continuous, "pattern", col)
	}
}
```

`PricingContext` provides `Dual(c)`, `Duals()`, `ReducedCost(obj, col)`, `Value(v)` (LP value of an existing variable), `LPObjective()`, `Depth()`, `Node()` and `AddVar`.

Rules:

- The bounds of an added column must contain 0, so that the solutions already computed stay valid.
- A column identical to an existing one (same bounds, cost, type and coefficients) is not added twice: `AddVar` returns the existing variable. Otherwise a column already fixed by branching would come back under another name and the algorithm could cycle.
- The LP bound prunes a node only once pricing has finished at that node. A node whose LP is infeasible is pruned: include columns that keep the master feasible (trivial columns, or expensive artificial variables).
- Variables and constraints added by callbacks stay in the `Model` after `Solve` (`m.NumVars()` counts the generated columns, `m.VarByIndex(j)` retrieves them).

### Three ways to use it

| Method | How | Example |
|---|---|---|
| LP relaxation by column generation | continuous variables, `Pricing` | `cuttingstock` (first part), `concurrentflow` |
| Price-and-branch | integer variables, `Pricing` at the root only (`if ctx.Depth() > 0 { return }`): columns are generated at the root, then branch-and-bound works on them | `cuttingstock` (second part) |
| Branch-and-price | integer variables, `Pricing` at every node: pricing accounts for branching at each node | `cuttingstock` with a larger `priceDepth` |

Price-and-branch gives a good solution, with no optimality guarantee beyond the gap between that solution and the root bound. Branch-and-price is exact but more expensive.

### Callbacks and disabled features

As soon as a callback is set, presolve is disabled, so that the variable and constraint indices seen by the callback stay those of the model. With `Pricing`, the built-in cuts, strong branching and propagation are disabled too: they assume a fixed set of columns.

### Column generation driven by the caller

You can also write your own loop, to keep control of the stopping rule, a Lagrangian bound or a rounding between rounds: `examples/asrs` does this. Use an incremental relaxation (section 3) rather than `Solve` at every round: `Solve` rebuilds and solves the master from scratch, while `rel.Solve()` starts from the previous basis (gains in the table of section 3).

## 8. What GoST does not do (yet)

- No quadratic objective or constraint, no indicator constraints, no SOS.
- No reading of the LP format (writing only).
- No irreducible infeasible subsystem (IIS), and no separate "infeasible or unbounded" status.
- No parallel tree: a solve uses one core.
- No warm start between two calls to `Model.Solve` (an incremental relaxation does it for LPs).

## 9. Going further

- [`examples/README.md`](../examples/README.md) lists every example, from the production model to the TSP on a real warehouse.
- The tests in `tests/mip/callbacks_test.go` show the callbacks on checked cases (`TestColumnGenerationCuttingStock`, `TestLazySubtourTSP`, `TestLPDualsAndRowGeneration`), and `tests/lp/relaxation_test.go` the incremental relaxation.
- `go test ./...` runs the whole suite, including 23 MIPLIB 3 instances.
