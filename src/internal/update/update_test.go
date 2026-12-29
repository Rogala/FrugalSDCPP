package update

import (
	"archive/zip"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestNewer(t *testing.T) {
	order := []string{"0.3.0-beta", "0.3.0", "0.3.1-beta", "0.3.10-beta", "0.4.0-beta", "1.0.0"}
	for i, a := range order {
		for j, b := range order {
			if newer(a, b) != (i > j) {
				t.Errorf("newer(%s, %s) = %v", a, b, newer(a, b))
			}
		}
	}
	if newer("cuda", "0.1.0") || newer("9.9.9-rc1", "0.1.0") {
		t.Error("an unknown name is not a version")
	}
}

func TestNewest(t *testing.T) {
	sum := strings.Repeat("a", 64)
	rel := func(v, digest, url string, flags string) string {
		n := assetName(v)
		return fmt.Sprintf(`{"tag_name":"v%s","html_url":"%stag/v%s"%s,"assets":[{"name":%q,"size":5,"digest":%q,"browser_download_url":"%s%s"}]}`,
			v, pages, v, flags, n, digest, url, n)
	}
	if assetName("1") == "" {
		t.Skip("no archive for this system")
	}
	good := pages + "download/x/"
	for _, c := range []struct{ name, list, current, want string }{
		{"the highest, not the first", rel("0.3.1-beta", "sha256:"+sum, good, "") + "," + rel("0.4.0-beta", "sha256:"+sum, good, `,"prerelease":true`), "0.3.0-beta", "0.4.0-beta"},
		{"same version", rel("0.3.0-beta", "sha256:"+sum, good, ""), "0.3.0-beta", ""},
		{"older", rel("0.2.0-beta", "sha256:"+sum, good, ""), "0.3.0-beta", ""},
		{"no checksum", rel("0.4.0", "", good, ""), "0.3.0-beta", ""},
		{"from elsewhere", rel("0.4.0", "sha256:"+sum, "https://example.com/", ""), "0.3.0-beta", ""},
		{"draft", rel("0.4.0", "sha256:"+sum, good, `,"draft":true`), "0.3.0-beta", ""},
		{"no beta for a stable version", rel("0.5.0-beta", "sha256:"+sum, good, `,"prerelease":true`), "0.4.0", ""},
		{"an engine", `{"tag_name":"windows-cuda-3f8aac4e4e27","html_url":"` + pages + `x"}`, "0.3.0-beta", ""},
	} {
		r, err := newest([]byte("["+c.list+"]"), c.current)
		got := ""
		if r != nil {
			got = r.Version
		}
		if err != nil || got != c.want {
			t.Errorf("%s: %q, want %q (%v)", c.name, got, c.want, err)
		}
	}
}

func put(t *testing.T, dir string, files map[string]string) {
	t.Helper()
	for name, text := range files {
		p := filepath.Join(dir, filepath.FromSlash(name))
		if err := os.MkdirAll(filepath.Dir(p), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(p, []byte(text), 0o755); err != nil {
			t.Fatal(err)
		}
	}
}

func tree(t *testing.T, dir string) map[string]string {
	t.Helper()
	out := map[string]string{}
	err := filepath.WalkDir(dir, func(p string, d os.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		b, err := os.ReadFile(p)
		rel, _ := filepath.Rel(dir, p)
		out[filepath.ToSlash(rel)] = string(b)
		return err
	})
	if err != nil {
		t.Fatal(err)
	}
	return out
}

func same(t *testing.T, what string, got, want map[string]string) {
	t.Helper()
	for k, v := range want {
		if got[k] != v {
			t.Errorf("%s: %s is %q, want %q", what, k, got[k], v)
		}
	}
	for k := range got {
		if _, ok := want[k]; !ok {
			t.Errorf("%s: %s should not be there", what, k)
		}
	}
}

func oldFiles() map[string]string {
	return map[string]string{"My program.exe": "old", "README.md": "old", "config.json": "mine", "sdcpp/cpu/a.dll": "old", "sdcpp/cpu/gone.dll": "old",
		"sdcpp/cuda12/sd-server": "mine", "models/README.md": "old", "models/vae/my.safetensors": "mine", "models/upscale_models/x.pth": "mine",
		"outputs/1.png": "mine", "ffmpeg/f": "mine", "src/a.go": "old"}
}

func newFiles() map[string]string {
	return map[string]string{programName(): "new", "README.md": "new", "config.json": "new", "sdcpp/cpu/a.dll": "new", "sdcpp/vulkan/v.dll": "new",
		"models/README.md": "new", "models/upscale_models/x.pth": "new", "models/upscale_models/y.pth": "new", "outputs/o": "new", "logs/l": "new", "src/b.go": "new"}
}

func TestSwap(t *testing.T) {
	home := t.TempDir()
	put(t, home, oldFiles())
	put(t, home, map[string]string{"previous/README.md": "very old", "previous/My program.exe": "very old"})
	fresh := filepath.Join(home, workDir, "new")
	put(t, fresh, newFiles())
	if err := swap(home, "My program.exe", fresh, "9.9.9", 0); err != nil {
		t.Fatal(err)
	}
	same(t, "after the update", tree(t, home), map[string]string{"My program.exe": "new", "README.md": "new", "config.json": "mine",
		"sdcpp/cpu/a.dll": "new", "sdcpp/vulkan/v.dll": "new", "sdcpp/cuda12/sd-server": "mine",
		"models/README.md": "new", "models/vae/my.safetensors": "mine", "models/upscale_models/x.pth": "mine", "models/upscale_models/y.pth": "new",
		"outputs/1.png": "mine", "ffmpeg/f": "mine", "src/b.go": "new",
		"previous/My program.exe": "old", "previous/README.md": "old", "previous/sdcpp/cpu/a.dll": "old", "previous/sdcpp/cpu/gone.dll": "old",
		"previous/models/README.md": "old", "previous/src/a.go": "old"})
}

// A folder of the person that happens to be called previous is moved aside, not deleted.
func TestSwapKeepsForeignPrevious(t *testing.T) {
	home := t.TempDir()
	put(t, home, oldFiles())
	put(t, home, map[string]string{"previous/cat.png": "mine"})
	fresh := filepath.Join(home, workDir, "new")
	put(t, fresh, newFiles())
	if err := swap(home, "My program.exe", fresh, "9.9.9", 0); err != nil {
		t.Fatal(err)
	}
	kept, _ := filepath.Glob(filepath.Join(home, "previous-*", "cat.png"))
	if len(kept) != 1 || exists(filepath.Join(home, "previous", "cat.png")) {
		t.Errorf("the person's folder is not kept: %v", kept)
	}
	if !ours(filepath.Join(home, "previous"), "My program.exe") {
		t.Error("the update does not know its own previous folder")
	}
}

// The power goes off after any number of moves: the next start has the whole old version again.
func TestRecover(t *testing.T) {
	for stop := 0; ; stop++ {
		home := t.TempDir()
		put(t, home, oldFiles())
		fresh := filepath.Join(home, workDir, "new")
		put(t, fresh, newFiles())
		list, err := units(home, "My program.exe", fresh)
		if err != nil {
			t.Fatal(err)
		}
		n, cut := 0, false
		step := func(from, to string) {
			if n++; n > stop {
				cut = true
				return
			}
			os.MkdirAll(filepath.Dir(to), 0o755)
			if err := os.Rename(from, to); err != nil {
				t.Fatal(err)
			}
		}
		var b strings.Builder
		for i, u := range list {
			if i > 0 {
				b.WriteString(",")
			}
			fmt.Fprintf(&b, `{"new":%q,"old":%q,"had":%v}`, u.New, u.Old, u.Had)
		}
		put(t, home, map[string]string{workDir + "/" + journalFile: `{"to":"9.9.9","units":[` + b.String() + `]}`})
		for _, u := range list {
			if u.Had && !cut {
				step(filepath.Join(home, u.Old), filepath.Join(home, previousDir, u.Old))
			}
			if !cut {
				step(filepath.Join(fresh, u.New), filepath.Join(home, u.Old))
			}
		}
		if err := Recover(home); err != nil {
			t.Fatal(stop, err)
		}
		same(t, fmt.Sprint("cut after ", stop), tree(t, home), oldFiles())
		if !cut {
			return
		}
	}
}

// A move in the middle fails: everything goes back.
func TestSwapFails(t *testing.T) {
	home := t.TempDir()
	put(t, home, oldFiles())
	fresh := filepath.Join(home, workDir, "new")
	put(t, fresh, newFiles())
	// A file where a folder must be: the unit in it fails after others have moved.
	if err := os.RemoveAll(filepath.Join(home, "models", "upscale_models")); err != nil {
		t.Fatal(err)
	}
	put(t, home, map[string]string{"models/upscale_models": "a file, not a folder"})
	want := without(tree(t, home), workDir)
	if err := swap(home, "My program.exe", fresh, "9.9.9", 0); err == nil {
		t.Fatal("no error")
	}
	same(t, "after a failed update", without(tree(t, home), workDir), want)
}

func without(m map[string]string, dir string) map[string]string {
	for k := range m {
		if strings.HasPrefix(k, dir+"/") {
			delete(m, k)
		}
	}
	return m
}

func TestUnzip(t *testing.T) {
	make := func(names ...string) string {
		p := filepath.Join(t.TempDir(), "a.zip")
		f, _ := os.Create(p)
		z := zip.NewWriter(f)
		for _, n := range names {
			w, err := z.CreateHeader(&zip.FileHeader{Name: n})
			if err != nil {
				t.Fatal(err)
			}
			if !strings.HasSuffix(n, `\`) && !strings.HasSuffix(n, "/") {
				w.Write([]byte("x"))
			}
		}
		z.Close()
		f.Close()
		return p
	}
	dst := filepath.Join(t.TempDir(), "new")
	if err := unpack(make(`FrugalSDCPP\outputs\`, `FrugalSDCPP\sdcpp\cpu\a.dll`, "FrugalSDCPP/README.md"), dst); err != nil {
		t.Fatal(err)
	}
	same(t, "unpacked", tree(t, dst), map[string]string{"sdcpp/cpu/a.dll": "x", "README.md": "x"})
	if fi, err := os.Stat(filepath.Join(dst, "outputs")); err != nil || !fi.IsDir() {
		t.Error("no empty folder", err)
	}
	for _, bad := range []string{"FrugalSDCPP/../x", `FrugalSDCPP\..\..\x`, "/etc/x", "other/x", "FrugalSDCPP/a/../../x"} {
		if err := unpack(make(bad), filepath.Join(t.TempDir(), "n")); err == nil {
			t.Error("accepted:", bad)
		}
	}
}
