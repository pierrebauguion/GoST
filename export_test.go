package gost

import "gost/internal/problem"

// ToProblemForTest exposes the internal problem form to external tests.
func ToProblemForTest(m *Model) *problem.Problem { return m.toProblem() }
