package sdcpp

import "testing"

func TestVersionRE(t *testing.T) {
	m := versionRE.FindStringSubmatch("stable-diffusion.cpp version master-1282-96eeca1+, commit 96eeca1")
	if m == nil || m[1] != "master-1282-96eeca1" {
		t.Fatalf("got %v", m)
	}
	for out, want := range map[string]string{
		"stable-diffusion.cpp version master-1282-96eeca1, commit 96eeca1": "master-1282-96eeca1",
		"stable-diffusion.cpp version unknown, commit 96eeca1":             Tag,
		"stable-diffusion.cpp version unknown, commit 1f84309":             "commit 1f84309",
	} {
		if got := versionOf(out); got != want {
			t.Errorf("%q: got %q, want %q", out, got, want)
		}
	}
}
