//go:build !windows

package update

import "syscall"

// startAgain becomes the new program: the process stays the same, so a terminal, a service and a Docker container go on.
func startAgain(exe string, args, env []string) error {
	return syscall.Exec(exe, append([]string{exe}, args...), env)
}
