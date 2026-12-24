package engine

import (
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// A config.json saved "UTF-8 with BOM" (Notepad, PowerShell 5.1) loads, and the Backend choice is written back
// without touching the other lines.
func TestConfigBOMAndServerChoice(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "config.json")
	text := "{\n  \"engine\": {\n    \"sd_server\": \"auto\",\n    \"threads\": 8\n  }\n}\n"
	if err := os.WriteFile(path, append([]byte("\xef\xbb\xbf"), text...), 0o644); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadConfig(path); err != nil && strings.Contains(err.Error(), "invalid character") {
		t.Fatalf("BOM not dropped: %v", err)
	}
	if err := SaveServerChoice(path, "vulkan"); err != nil {
		t.Fatal(err)
	}
	got, _ := os.ReadFile(path)
	if want := strings.Replace(text, `"auto"`, `"vulkan"`, 1); string(got) != want {
		t.Fatalf("got %q, want %q", got, want)
	}
}

// The threads of Settings are written back without touching the other lines, also into a file that has no such line.
func TestSaveThreads(t *testing.T) {
	path := filepath.Join(t.TempDir(), "config.json")
	for _, c := range []struct{ in, want string }{
		{"{\n  \"engine\": {\n    \"sd_server\": \"auto\",\n    \"threads\": 0\n  }\n}\n", "{\n  \"engine\": {\n    \"sd_server\": \"auto\",\n    \"threads\": 6\n  }\n}\n"},
		{"{\"engine\": {\n    \"sd_server\": \"auto\"}}", "{\"engine\": {\n    \"threads\": 6,\n    \"sd_server\": \"auto\"}}"},
	} {
		if err := os.WriteFile(path, []byte(c.in), 0o644); err != nil {
			t.Fatal(err)
		}
		if err := SaveThreads(path, 6); err != nil {
			t.Fatal(err)
		}
		if got, _ := os.ReadFile(path); string(got) != c.want {
			t.Errorf("got %q, want %q", got, c.want)
		}
	}
}
