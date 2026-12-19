//go:build !windows && !linux

package engine

import "os/exec"

// Other systems: sd-server is stopped by Engine.Stop on a normal exit only.
func prepareChild(cmd *exec.Cmd) {}

func bindChild(cmd *exec.Cmd) {}
