package engine

import (
	"os/exec"
	"syscall"
)

// prepareChild asks Linux to kill sd-server when FrugalSDCPP dies, so it cannot keep its RAM after a crash.
func prepareChild(cmd *exec.Cmd) {
	cmd.SysProcAttr = &syscall.SysProcAttr{Pdeathsig: syscall.SIGKILL}
}

func bindChild(cmd *exec.Cmd) {}
