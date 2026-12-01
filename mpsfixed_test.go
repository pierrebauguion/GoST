package gost_test

import (
	"math"
	"strings"
	"testing"

	"gost/mps"
)

// TestMPSFixedFormat reads a fixed-format MPS file whose names contain
// spaces (as in the Netlib model forplan), which the free-format reading
// rejects: min x + 2y s.t. x + y >= 1 ("ROW 1"), x <= 0.25 ("BND 1").
func TestMPSFixedFormat(t *testing.T) {
	// fixed builds a data line with its fields at columns 2, 5, 15, 25, 40
	// and 50 (1-based).
	fixed := func(f ...string) string {
		cols := []int{1, 4, 14, 24, 39, 49}
		line := []byte(strings.Repeat(" ", 61))
		for k, v := range f {
			copy(line[cols[k]:], v)
		}
		return strings.TrimRight(string(line), " ")
	}
	src := strings.Join([]string{
		"NAME          FIXED TEST",
		"ROWS",
		fixed("N", "COST 0"),
		fixed("G", "ROW 1"),
		"COLUMNS",
		fixed("", "X 1", "COST 0", "1.", "ROW 1", "1."),
		fixed("", "Y 1", "COST 0", "2.", "ROW 1", "1."),
		"RHS",
		fixed("", "RHS", "ROW 1", "1."),
		"BOUNDS",
		fixed("UP", "BND 1", "X 1", "0.25"),
		"ENDATA",
	}, "\n")
	m, err := mps.Read(strings.NewReader(src))
	if err != nil {
		t.Fatal(err)
	}
	r := m.SolveRelaxation()
	if r.Status != "optimal" || math.Abs(r.Objective-1.75) > 1e-9 {
		t.Fatalf("got %s %g, want optimal 1.75", r.Status, r.Objective)
	}
}
