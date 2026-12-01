package gost

import (
	"gost/internal/problem"
	"gost/internal/testhooks"
)

func init() {
	testhooks.ToProblem = func(m any) *problem.Problem { return m.(*Model).toProblem() }
}
