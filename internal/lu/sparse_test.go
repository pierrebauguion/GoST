package lu

import (
	"math"
	"math/rand"
	"testing"
)

// TestHyperSparse compares the hyper-sparse FTRAN/BTRAN with the dense
// solves, through a sequence of Forrest–Tomlin updates whose spikes are
// saved alternately by the dense and the hyper-sparse FTRAN.
func TestHyperSparse(t *testing.T) {
	saveIn, saveOut := HyperIn, HyperOut
	defer func() { HyperIn, HyperOut = saveIn, saveOut }()
	rng := rand.New(rand.NewSource(7))
	for trial := 0; trial < 150; trial++ {
		m := 2 + rng.Intn(80)
		d := randomBasis(rng, m, 0.04)
		f := New(m)
		if s := f.Factorize(m, d.colFunc()); s != nil {
			continue
		}
		sparseVec := func(k int) ([]float64, []int) {
			b := make([]float64, m)
			var nz []int
			k = min(k, m)
			for len(nz) < k {
				i := rng.Intn(m)
				if b[i] == 0 {
					b[i] = rng.NormFloat64()
					nz = append(nz, i)
				}
			}
			return b, nz
		}
		upd := 0
		check := func(what string, got []float64, nz []int, want []float64) {
			mx := 0.0
			for _, v := range want {
				mx = math.Max(mx, math.Abs(v))
			}
			if e := maxDiff(got, want); e > 1e-9*(1+mx) {
				t.Fatalf("trial %d %s: error %g (m=%d, upd=%d, hyper=%v)", trial, what, e, m, upd, HyperIn > 1)
			}
			in := make([]bool, m)
			for _, i := range nz {
				if in[i] {
					t.Fatalf("trial %d %s: duplicate %d in the nonzero list", trial, what, i)
				}
				in[i] = true
			}
			for i, v := range got {
				if v != 0 && !in[i] {
					t.Fatalf("trial %d %s: nonzero %d missing from the list", trial, what, i)
				}
			}
		}
		for upd = 0; upd <= 50; upd++ {
			// Hyper-sparse or dense, at random (the kinds keep histories).
			if rng.Intn(2) == 0 {
				HyperIn, HyperOut = 2, 2
			} else {
				HyperIn, HyperOut = 0, 0
			}
			b, nz := sparseVec(1 + rng.Intn(3))
			want := append([]float64(nil), b...)
			f.FTRAN(want)
			got := append([]float64(nil), b...)
			out := f.FTRANSp(got, nz, KindAux)
			check("ftran", got, out, want)

			y, nzy := sparseVec(1 + rng.Intn(3))
			wantY := append([]float64(nil), y...)
			f.BTRAN(wantY)
			gotY := append([]float64(nil), y...)
			outY := f.BTRANSp(gotY, nzy)
			check("btran", gotY, outY, wantY)

			// Replace a column; its spike is saved by FTRANSp.
			pos := rng.Intn(m)
			nc := make([]float64, m)
			var nnc []int
			for i := range nc {
				if rng.Float64() < 0.08 {
					nc[i] = rng.NormFloat64()
				}
			}
			nc[rng.Intn(m)] += 2
			for i, v := range nc {
				if v != 0 {
					nnc = append(nnc, i)
				}
			}
			alpha := append([]float64(nil), nc...)
			f.FTRANSp(alpha, nnc, KindColumn)
			if math.Abs(alpha[pos]) < 1e-2 {
				continue
			}
			if !f.Update(pos, alpha) {
				t.Fatalf("trial %d: update failed", trial)
			}
			d.cols[pos] = nc
			// Check the factor against the matrix.
			x := make([]float64, m)
			for i := range x {
				x[i] = rng.NormFloat64()
			}
			bb := d.mul(x)
			f.FTRAN(bb)
			if e := maxDiff(bb, x); e > 1e-5*(1+maxAbs(x)) {
				t.Fatalf("trial %d upd %d: factor drift %g", trial, upd, e)
			}
		}
	}
}

func maxAbs(a []float64) float64 {
	m := 0.0
	for _, v := range a {
		m = math.Max(m, math.Abs(v))
	}
	return m
}
