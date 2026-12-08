package mip

import (
	"math"
	"testing"
)

// TestFinishCutClearsWorkVector checks that finishCut clears every entry
// of its work vector pi on every return path. The GMI and c-MIR separators
// reuse one pi for all the cuts of a round; an early return (here: a tiny
// coefficient on a variable with an infinite bound, which cannot be
// relaxed) used to leave the other entries set, and they were added to
// the next cut, making it invalid: rmatr100-p10 (MIPLIB 2017) was
// "solved" at 454 instead of 423, and three other instances got a bound
// above their optimum.
func TestFinishCutClearsWorkVector(t *testing.T) {
	s := &solver{
		n:   3,
		lo0: []float64{0, 0, 0},
		up0: []float64{1, 1, math.Inf(1)},
		x:   []float64{0.5, 0.5, 0},
	}
	pi := []float64{1, 1, 1e-12}                           // x2 unbounded above, coefficient too small to keep
	if _, ok := s.finishCut(pi, 1.5, []int{2, 0, 1}); ok { // the bad entry first
		t.Fatalf("cut accepted although a tiny coefficient sits on an unbounded variable")
	}
	for j, v := range pi {
		if v != 0 {
			t.Fatalf("pi[%d] = %v left set after finishCut", j, v)
		}
	}
	// And on success.
	pi = []float64{1, 1, 0}
	if _, ok := s.finishCut(pi, 1.5, []int{0, 1}); !ok {
		t.Fatalf("violated cut x0 + x1 >= 1.5 at (0.5, 0.5) rejected")
	}
	for j, v := range pi {
		if v != 0 {
			t.Fatalf("pi[%d] = %v left set after an accepted cut", j, v)
		}
	}
}
