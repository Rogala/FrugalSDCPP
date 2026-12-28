package output

import (
	"bytes"
	"image"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestGallery(t *testing.T) {
	base := t.TempDir()
	s := &Saver{Dir: filepath.Join(base, "outputs")}
	if list, n := s.List("", 0, 10); len(list) != 0 || n != 0 || len(s.Days()) != 0 {
		t.Fatal("pictures in a folder that does not exist yet")
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewRGBA(image.Rect(0, 0, 600, 300))); err != nil {
		t.Fatal(err)
	}
	now := time.Date(2026, 12, 23, 12, 0, 0, 0, time.Local)
	for i := range 3 {
		day := now.AddDate(0, 0, i)
		p, err := s.Save(buf.Bytes(), "лампа\nSteps: 8", "create", int64(i), day)
		if err != nil {
			t.Fatal(err)
		}
		_ = os.Chtimes(p, day, day)
	}
	_ = os.WriteFile(filepath.Join(s.Dir, "notes.txt"), []byte("x"), 0o644)
	_ = os.WriteFile(filepath.Join(base, "secret.png"), buf.Bytes(), 0o644)

	list, n := s.List("", 0, 2)
	if n != 3 || len(list) != 2 || list[0].File != "2026-12-25/00001-create-2.png" {
		t.Fatalf("list: %d %+v", n, list)
	}
	if p := list[0]; p.Width != 600 || p.Height != 300 || p.Parameters != "лампа\nSteps: 8" {
		t.Fatalf("head: %+v", p)
	}
	if list, _ = s.List("", 2, 10); len(list) != 1 || list[0].File != "2026-12-23/00001-create-0.png" {
		t.Fatalf("second page: %+v", list)
	}
	if list, _ = s.List("", 99, 10); len(list) != 0 {
		t.Fatal("pictures after the last one")
	}
	if d := s.Days(); len(d) != 3 || d[0].Day != "2026-12-25" || d[0].Count != 1 || d[0].Cover != "2026-12-25/00001-create-2.png" {
		t.Fatalf("days: %+v", d)
	}
	if list, n = s.List("2026-12-24", 0, 10); n != 1 || list[0].File != "2026-12-24/00001-create-1.png" {
		t.Fatalf("one day: %d %+v", n, list)
	}
	if _, n = s.List("..", 0, 10); n != 0 {
		t.Fatal("listed the folder above")
	}
	for _, bad := range []string{"../secret.png", "/etc/passwd", "notes.txt", "", "2026-12-25", `..\secret.png`, "2026-12-25/../../secret.png"} {
		if f, err := s.Open(bad); err == nil {
			f.Close()
			t.Errorf("opened %q", bad)
		}
	}
	if os.Symlink(filepath.Join(base, "secret.png"), filepath.Join(s.Dir, "link.png")) == nil {
		if f, err := s.Open("link.png"); err == nil {
			f.Close()
			t.Error("a link led out of the folder")
		}
	}
	var small bytes.Buffer
	if err := s.Thumb(&small, "2026-12-25/00001-create-2.png", 256); err != nil {
		t.Fatal(err)
	}
	if c, err := jpeg.DecodeConfig(&small); err != nil || c.Width != 256 || c.Height != 128 {
		t.Fatalf("thumbnail: %+v %v", c, err)
	}
}

// A raw picture of the engine carries its own "parameters"; the ones Save adds stand first and count.
func TestReadHeadTwoParameters(t *testing.T) {
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewGray(image.Rect(0, 0, 8, 4))); err != nil {
		t.Fatal(err)
	}
	data := buf.Bytes()
	for _, text := range []string{"engine", "ours"} {
		var err error
		if data, err = withText(data, "parameters", text); err != nil {
			t.Fatal(err)
		}
	}
	if w, h, params := readHead(bytes.NewReader(data)); w != 8 || h != 4 || params != "ours" {
		t.Fatalf("got %dx%d %q", w, h, params)
	}
}
