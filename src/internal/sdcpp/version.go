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
	Version string `json:"version"`           // sd.cpp tag, e.g. "master-1282-96eeca1"
	Patches string `json:"patches,omitempty"` // fingerprint of the FrugalSDCPP patches; empty for an official build
}

var (
	versionRE = regexp.MustCompile(`version\s+(\S+?)\+?,`)
	commitRE  = regexp.MustCompile(`commit\s+([0-9a-f]{7,40})`)
)

// versionOf reads the tag from sd-server --version. The official CUDA build says "version unknown, commit
// 96eeca1" (home, GT 1030, 2026-12-19): a commit that ends Tag is that tag, another one is shown as the commit.
func versionOf(out string) string {
	v := ""
	if m := versionRE.FindStringSubmatch(out); m != nil {
		v = m[1]
	}
	if v != "" && v != "unknown" {
		return v
	}
	if m := commitRE.FindStringSubmatch(out); m != nil {
		if strings.HasSuffix(Tag, "-"+m[1]) {
			return Tag
		}
		return "commit " + m[1]
	}
	return v
}

// Describe asks the sd-server at server for its version ("stable-diffusion.cpp version master-1282-96eeca1+,
// commit 96eeca1", about 40 ms) and reads patches.stamp next to it, which our builds carry. build names the kind;
// empty, it is guessed from the folder name. An empty Version means it could not be read (no file, or no answer
// within wait).
func Describe(server, build string, wait time.Duration) Info {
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
	ctx, cancel := context.WithTimeout(context.Background(), wait)
	defer cancel()
	out, err := exec.CommandContext(ctx, server, "--version").CombinedOutput()
	if err != nil && len(out) == 0 {
		return in
	}
	in.Version = versionOf(string(out))
	return in
}
