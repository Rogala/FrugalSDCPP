package sdcpp

import "testing"

func TestVersionRE(t *testing.T) {
	m := versionRE.FindStringSubmatch("stable-diffusion.cpp version master-1266-da36a8e+, commit da36a8e")
	if m == nil || m[1] != "master-1266-da36a8e" {
		t.Fatalf("got %v", m)
	}
	for out, want := range map[string]string{
		"stable-diffusion.cpp version master-1266-da36a8e, commit da36a8e": "master-1266-da36a8e",
		"stable-diffusion.cpp version unknown, commit da36a8e":             Tag,
		"stable-diffusion.cpp version unknown, commit 1f84309":             "commit 1f84309",
	} {
		if got := versionOf(out); got != want {
			t.Errorf("%q: got %q, want %q", out, got, want)
		}
	}
}
