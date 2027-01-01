package web

import (
	"bytes"
	"context"
	"io/fs"
	"net/http"
	"net/http/httptest"
	"os"
	"os/exec"
	"strings"
	"testing"
	"time"
)

// errorsToPage writes what goes wrong in the scripts into the page, where --dump-dom shows it.
const errorsToPage = `<script>addEventListener("error", (e) => {
  const fault = [e.message, (e.filename || "").split("/").pop(), e.lineno].join(" ");
  if (e.message) document.documentElement.dataset.fault = (document.documentElement.dataset.fault || "") + "[" + fault + "]";
}, true);</script>`

// TestPageLoads opens the page in the browser of this PC (Edge, Chrome or Chromium; without one it is skipped): a mistake in
// app.js leaves the page empty, and no other test sees it (home, 2027-01-01).
func TestPageLoads(t *testing.T) {
	browser := ""
	for _, p := range []string{os.Getenv("ProgramFiles(x86)") + `\Microsoft\Edge\Application\msedge.exe`, os.Getenv("ProgramFiles") + `\Google\Chrome\Application\chrome.exe`, "chromium", "google-chrome", "chrome"} {
		if f, err := exec.LookPath(p); err == nil {
			browser = f
			break
		}
	}
	if browser == "" {
		t.Skip("no browser on this PC")
	}
	index, err := fs.ReadFile(Files, "index.html")
	if err != nil {
		t.Fatal(err)
	}
	index = bytes.Replace(index, []byte("<script>"), []byte(errorsToPage+"<script>"), 1)
	files := http.FileServerFS(Files)
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch {
		case r.URL.Path == "/":
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = w.Write(index)
		case strings.HasPrefix(r.URL.Path, "/api/"):
			http.Error(w, "no server in this test", http.StatusServiceUnavailable)
		default:
			files.ServeHTTP(w, r)
		}
	}))
	defer srv.Close()
	dir, err := os.MkdirTemp("", "page")
	if err != nil {
		t.Fatal(err)
	}
	defer func() { // the browser closes its files a moment after its end
		for i := 0; i < 20 && os.RemoveAll(dir) != nil; i++ {
			time.Sleep(200 * time.Millisecond)
		}
	}()
	ctx, stop := context.WithTimeout(context.Background(), 60*time.Second)
	defer stop()
	args := []string{"--headless=new", "--disable-gpu", "--no-first-run", "--disable-extensions", "--lang=en-US", "--accept-lang=en-US", "--user-data-dir=" + dir, "--virtual-time-budget=4000", "--dump-dom", srv.URL + "/"}
	if os.Getuid() == 0 {
		args = append([]string{"--no-sandbox"}, args...)
	}
	cmd := exec.CommandContext(ctx, browser, args...)
	cmd.WaitDelay = time.Second
	pipe, err := cmd.StdoutPipe()
	if err == nil {
		err = cmd.Start()
	}
	if err != nil {
		t.Skipf("the browser does not start here: %v", err)
	}
	page, buf := "", make([]byte, 64<<10)
	for !strings.HasSuffix(strings.TrimSpace(page), "</html>") { // Edge sometimes stays open after it has written the page
		n, err := pipe.Read(buf)
		page += string(buf[:n])
		if err != nil {
			break
		}
	}
	stop()
	_ = cmd.Wait()
	if page == "" {
		t.Skip("the browser wrote nothing")
	}
	if _, fault, ok := strings.Cut(page, `data-fault="`); ok {
		t.Errorf("the page has a mistake: %s", fault[:min(len(fault), 600)])
	}
	if !strings.Contains(page, ">Start</button>") {
		t.Errorf("the page did not draw its Start button (%d bytes): %s", len(page), around(page, `@click="generate()"`))
	}
}

func around(page, word string) string {
	_, after, _ := strings.Cut(page, word)
	return after[:min(len(after), 160)]
}
