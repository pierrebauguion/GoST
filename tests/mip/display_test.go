package miptests

import (
	"strings"
	"testing"

	"gost"
)

// TestDisplay checks the LP text of a small model (names to sanitize,
// bounds, ranged row, integer and binary sections, empty column) and the
// solution report of the 2-D knapsack of examples/knapsack2d.
func TestDisplay(t *testing.T) {
	m := gost.NewModel("display")
	x := m.AddVar(0, 1, 3, gost.Binary, "x")
	y := m.AddVar(-2, 5, -1, gost.Integer, "2y")                       // starts with a digit
	z := m.AddVar(gost.Inf*-1, gost.Inf, 0.5, gost.Continuous, "free") // keyword
	m.AddVar(0, gost.Inf, 0, gost.Continuous, "")                      // no name, used nowhere
	m.AddConstr(gost.NewExpr().Add(2, x).Add(-1, y).Add(1, z), gost.LessEq, 4, "c 1")
	m.AddRange(gost.NewExpr().Add(1, x).Add(1, z), -1, 2.5, "r")
	m.SetSense(gost.Maximize)
	want := `\ Model display
\ 4 variables (1 binary, 1 integer, 2 continuous), 2 constraints (1 <=, 0 >=, 0 =, 1 ranged), 5 nonzeros
Maximize
 obj: 3 x - _2y + 0.5 _free
Subject To
 c_1: 2 x - _2y + _free <= 4
 r_lo: x + _free >= -1
 r_up: x + _free <= 2.5
Bounds
 -2 <= _2y <= 5
 _free free
 x3 >= 0
Binaries
 x
Generals
 _2y
End
`
	if got := m.String(); got != want {
		t.Errorf("LP text:\n%s\nwant:\n%s", got, want)
	}

	// Knapsack: max 5a + 4b + 3c, 2a + 3b + c ≤ 4, 3a + b + 2c ≤ 4: b = c = 1, value 7.
	k := gost.NewModel("knap")
	a := k.AddVar(0, 1, 0, gost.Binary, "a")
	b := k.AddVar(0, 1, 0, gost.Binary, "b")
	c := k.AddVar(0, 1, 0, gost.Binary, "c")
	k.SetObjective(gost.NewExpr().Add(5, a).Add(4, b).Add(3, c), gost.Maximize)
	k.AddConstr(gost.NewExpr().Add(2, a).Add(3, b).Add(1, c), gost.LessEq, 4, "time")
	k.AddConstr(gost.NewExpr().Add(3, a).Add(1, b).Add(2, c), gost.LessEq, 4, "volume")
	res, err := k.Solve(gost.DefaultParams())
	if err != nil || res.Status != gost.StatusOptimal || res.Objective != 7 {
		t.Fatalf("knapsack: %v %v %v", err, res.Status, res.Objective)
	}
	rep := k.Report(res)
	tables := `
Variables: 2 of 3 nonzero
  variable  type  value  lower  upper  obj
  b            B      1      0      1    4
  c            B      1      0      1    3

Constraints: 2 (1 binding, marked *)
  constraint  activity  lower  upper  slack
  time               4   -inf      4      0  *
  volume             3   -inf      4      1
`
	if !strings.HasPrefix(rep, "Model knap: optimal, objective 7, ") || !strings.HasSuffix(rep, tables) {
		t.Errorf("report:\n%s\nwant the tables:%s", rep, tables)
	}
	if !strings.Contains(k.Summary(), "3 variables (3 binary, 0 integer, 0 continuous), 2 constraints (2 <=") {
		t.Errorf("summary: %s", k.Summary())
	}
}
