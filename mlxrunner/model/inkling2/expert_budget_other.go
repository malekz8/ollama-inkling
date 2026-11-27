//go:build !darwin

package inkling2

import "errors"

func totalMemoryBytes() (int64, error) { return 0, errors.New("total memory: unsupported") }
