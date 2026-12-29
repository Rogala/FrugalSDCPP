package update

import (
	"os"
	"strings"
)

// AddrEnv is the address the page is open at: the program that starts again waits for it and opens no second page.
const AddrEnv = "FRUGALSDCPP_RESTART_ADDR"

// StartAgain starts the program at exe with the arguments of this one. It returns only on an error.
func StartAgain(exe, addr, fail string) error {
	var env []string
	for _, e := range os.Environ() {
		if !strings.HasPrefix(e, AddrEnv+"=") && !strings.HasPrefix(e, ErrorEnv+"=") {
			env = append(env, e)
		}
	}
	env = append(env, AddrEnv+"="+addr)
	if fail != "" {
		env = append(env, ErrorEnv+"="+fail)
	}
	return startAgain(exe, os.Args[1:], env)
}
