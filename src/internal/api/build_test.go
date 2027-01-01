package api

import (
	"os"
	"path/filepath"
	"slices"
	"testing"

	"frugalsdcpp/internal/engine"
	"frugalsdcpp/internal/hardware"
	"frugalsdcpp/internal/sdcpp"
)

// An engine that waits for its build gets the fast attention as soon as the build is unpacked, not at the next start.
func TestUseBuild(t *testing.T) {
	dir, b := t.TempDir(), sdcpp.Builds["cuda12"]
	s := &Server{SdcppDir: dir, Hardware: &hardware.Info{GPUs: []hardware.GPU{{Vendor: "nvidia", Name: "RTX 5060", VRAMMB: 8151, Compute: 12}}}}
	cfg := engine.Config{Attentions: sdcpp.Attentions(dir, b, s.pc())}
	if len(cfg.Attentions) != 0 {
		t.Fatalf("before the download: %v", cfg.Attentions)
	}
	if err := os.MkdirAll(filepath.Join(dir, b.Name), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, b.Name, "patches.stamp"), []byte(b.Stamp), 0o644); err != nil {
		t.Fatal(err)
	}
	s.useBuild(&cfg, b)
	if !slices.Contains(cfg.Attentions, "sage2++") || cfg.Server != sdcpp.Server(dir, b) {
		t.Errorf("after the download: %v, %s", cfg.Attentions, cfg.Server)
	}
}
