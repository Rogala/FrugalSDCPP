package update

import (
	"os"
	"os/exec"
)

// startAgain runs the program in the same console window and ends this one: the window stays as long as one of them lives.
func startAgain(exe string, args, env []string) error {
	cmd := exec.Command(exe, args...)
	cmd.Env, cmd.Stdin, cmd.Stdout, cmd.Stderr = env, os.Stdin, os.Stdout, os.Stderr
	if err := cmd.Start(); err != nil {
		return err
	}
	os.Exit(0)
	return nil
}
