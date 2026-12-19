package sdcpp

import (
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"time"
)

// Info tells which stable-diffusion.cpp a build is, for the UI, the problem report and the release notes.
type Info struct {
	Build   string `json:"build"`             // "cpu", "vulkan" or "cuda12"
	Version string `json:"version"`           // sd.cpp tag, e.g. "master-1266-da36a8e"
	Patches string `json:"patches,omitempty"` // fingerprint of the FrugalSDCPP patches; empty for an official build
}

var versionRE = regexp.MustCompile(`version\s+(\S+?)\+?,`)

// Describe asks the sd-server at server for its version ("stable-diffusion.cpp version master-1266-da36a8e+,
// commit da36a8e", about 40 ms) and reads patches.stamp next to it, which our builds carry. build names the kind;
// empty, it is guessed from the folder name. An empty Version means it could not be read (no file, or no answer
// within 5 s).
func Describe(server, build string) Info {
	in := Info{Build: build}
	if in.Build == "" {
		dir := strings.ToLower(filepath.Base(filepath.Dir(server)))
		switch {
		case strings.Contains(dir, "vulkan"):
			in.Build = "vulkan"
		case strings.Contains(dir, "cuda"):
			in.Build = "cuda12"
		default:
			in.Build = "cpu"
		}
	}
	if s, err := os.ReadFile(filepath.Join(filepath.Dir(server), "patches.stamp")); err == nil {
		in.Patches = strings.TrimSpace(string(s))
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	out, err := exec.CommandContext(ctx, server, "--version").CombinedOutput()
	if err != nil && len(out) == 0 {
		return in
	}
	if m := versionRE.FindSubmatch(out); m != nil {
		in.Version = string(m[1])
	}
	return in
}
