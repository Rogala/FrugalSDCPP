package sdcpp

import "testing"

func TestVersionRE(t *testing.T) {
	m := versionRE.FindStringSubmatch("stable-diffusion.cpp version master-1266-da36a8e+, commit da36a8e")
	if m == nil || m[1] != "master-1266-da36a8e" {
		t.Fatalf("got %v", m)
	}
	m = versionRE.FindStringSubmatch("stable-diffusion.cpp version master-1266-da36a8e, commit da36a8e")
	if m == nil || m[1] != "master-1266-da36a8e" {
		t.Fatalf("got %v", m)
	}
}
