// Package testhooks gives the test packages (tests/...) access to internals
// of the gost package without widening its public API: gost fills the
// hooks in its init function.
package testhooks

import "gost/internal/problem"

// ToProblem converts a *gost.Model to the internal problem form (minimization,
// as solved by the simplex and the MIP solver).
var ToProblem func(m any) *problem.Problem
