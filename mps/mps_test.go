package mps_test

import (
	"bytes"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"gost"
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

func TestMPSRoundTrip(t *testing.T) {
	m, err := mps.ReadFile(filepath.Join("..", "tests", "testdata", "p0033.mps.gz"))
	if err != nil {
		t.Fatal(err)
	}
	var buf bytes.Buffer
	if err := mps.Write(&buf, m); err != nil {
		t.Fatal(err)
	}
	m2, err := mps.Read(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if m2.NumVars() != m.NumVars() || m2.NumConstrs() != m.NumConstrs() {
		t.Fatalf("size mismatch")
	}
	r, _ := m2.Solve(gost.DefaultParams())
	if math.Abs(r.Objective-3089) > 1e-6 {
		t.Fatalf("roundtrip objective %v", r.Objective)
	}
}
