//go:build !darwin

package inkling2

import "os"

// disableFileCache is a no-op where F_NOCACHE does not exist.
func disableFileCache(*os.File) error { return nil }
