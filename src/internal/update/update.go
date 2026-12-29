// Package update finds a newer FrugalSDCPP on GitHub and, when the person agrees, puts it in the place of this one.
//
// The program's own files are replaced; models, pictures, videos, logs, config.json, the downloaded CUDA engine and
// FFmpeg are not touched. The replaced files stay in previous/ until the next update.
package update

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/sdcpp"
	"frugalsdcpp/internal/version"
)

// Where the releases are. Variables only for the tests (-ldflags -X).
var (
	api   = "https://api.github.com/repos/Rogala/FrugalSDCPP/releases?per_page=30"
	pages = "https://github.com/Rogala/FrugalSDCPP/releases/"
)

// ErrorEnv carries the reason of a failed swap to the program that is started again after it.
const ErrorEnv = "FRUGALSDCPP_UPDATE_ERROR"

const (
	workDir     = ".update"  // the download and the unpacked new version
	previousDir = "previous" // the files the last update replaced
	journalFile = "journal.json"
)

// Release is a version people can get.
type Release struct {
	Version string
	Page    string
	Asset   sdcpp.Asset
}

// Status is what the page shows.
type Status struct {
	Current string `json:"current"`
	Check   bool   `json:"check"`             // look for new versions at the start
	Version string `json:"version,omitempty"` // the newer one; empty: none is known
	Page    string `json:"page,omitempty"`
	Size    int64  `json:"size,omitempty"`
	// Supported: this copy can replace itself. Not so in a folder with git, or where the program's files are not together.
	Supported bool   `json:"supported"`
	State     string `json:"state"` // idle, downloading, unpacking, waiting (for a picture), installing, failed
	Done      int64  `json:"done,omitempty"`
	Total     int64  `json:"total,omitempty"`
	Error     string `json:"error,omitempty"`
	Checked   bool   `json:"checked"` // GitHub has answered since the start
}

// Updater belongs to one program folder.
type Updater struct {
	Exe  string // the full path of the running program, asked at the start: after a swap Linux would name the old file
	Home string // its folder

	mu        sync.Mutex
	supported bool
	check     bool
	checked   bool
	found     *Release
	state     string
	err       string
	down      sdcpp.Downloader
}

// New looks at the folder of the running program; home and sdcppDir are those of config.json.
func New(exe, home, sdcppDir string, check bool) *Updater {
	u := &Updater{Exe: exe, Home: filepath.Dir(exe), check: check, state: "idle"}
	u.supported = supported(exe, home, sdcppDir)
	if e := os.Getenv(ErrorEnv); e != "" {
		u.state, u.err = "failed", e
	}
	return u
}

func exists(p string) bool { _, err := os.Lstat(p); return err == nil }

func supported(exe, home, sdcppDir string) bool {
	dir := filepath.Dir(exe)
	same := func(a, b string) bool {
		x, e1 := os.Stat(a)
		y, e2 := os.Stat(b)
		return e1 == nil && e2 == nil && os.SameFile(x, y)
	}
	return assetName("0") != "" && same(dir, home) && same(filepath.Join(dir, "sdcpp"), sdcppDir) &&
		exists(filepath.Join(dir, "sdcpp", "cpu")) && exists(filepath.Join(dir, "README.md")) &&
		!exists(filepath.Join(dir, ".git")) && !exists(filepath.Join(filepath.Dir(dir), ".git")) // a developer's copy
}

// assetName is the archive for this system; empty: there is none.
func assetName(v string) string {
	switch runtime.GOOS + "/" + runtime.GOARCH {
	case "windows/amd64":
		return "FrugalSDCPP-" + v + "-win-x64.zip"
	case "linux/amd64":
		return "FrugalSDCPP-" + v + "-linux-x64.tar.gz"
	}
	return ""
}

// Status returns the current state.
func (u *Updater) Status() Status {
	p := u.down.Progress()
	u.mu.Lock()
	defer u.mu.Unlock()
	s := Status{Current: version.Version, Check: u.check, Checked: u.checked, Supported: u.supported, State: u.state, Error: u.err}
	if u.found != nil {
		s.Version, s.Page, s.Size = u.found.Version, u.found.Page, u.found.Asset.Size
	}
	if u.state == "downloading" {
		s.Done, s.Total = p.Done, p.Total
	}
	return s
}

// SetCheck switches the look at the start on or off.
func (u *Updater) SetCheck(on bool) { u.mu.Lock(); u.check = on; u.mu.Unlock() }

// Watch looks for a new version now and then once a day while that is switched on.
func (u *Updater) Watch() {
	for {
		pause := 24 * time.Hour
		if u.Status().Check && u.Look(context.Background()) != nil {
			pause = 30 * time.Minute // no internet is no reason to bother the person
		}
		time.Sleep(pause)
	}
}

// Look asks GitHub for the newest version.
func (u *Updater) Look(ctx context.Context) error {
	ctx, cancel := context.WithTimeout(ctx, 20*time.Second)
	defer cancel()
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, api, nil)
	if err != nil {
		return err
	}
	req.Header.Set("User-Agent", "FrugalSDCPP") // without it GitHub refuses; it says nothing about the PC
	resp, err := http.DefaultClient.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("GitHub: %s", resp.Status)
	}
	data, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return err
	}
	r, err := newest(data, version.Version)
	if err != nil {
		return err
	}
	u.mu.Lock()
	defer u.mu.Unlock()
	u.checked = true
	if u.state == "idle" || u.state == "failed" {
		u.found = r
	}
	return nil
}

var versionRe = regexp.MustCompile(`^(\d+)\.(\d+)\.(\d+)(-beta)?$`)

// number makes versions comparable: 0.3.1-beta < 0.3.1 < 0.3.2-beta.
func number(v string) (n [4]int, ok bool) {
	m := versionRe.FindStringSubmatch(v)
	if m == nil {
		return n, false
	}
	for i := range 3 {
		n[i], _ = strconv.Atoi(m[i+1])
	}
	if m[4] == "" {
		n[3] = 1
	}
	return n, true
}

func newer(a, b string) bool {
	x, ok1 := number(a)
	y, ok2 := number(b)
	if !ok1 || !ok2 {
		return false
	}
	for i := range x {
		if x[i] != y[i] {
			return x[i] > y[i]
		}
	}
	return false
}

// newest picks the highest version above current that has a checked archive for this system; nil: none. The releases of
// the engine have other tags. Betas are offered to those who have a beta.
func newest(data []byte, current string) (*Release, error) {
	var list []struct {
		Tag        string `json:"tag_name"`
		Page       string `json:"html_url"`
		Draft      bool   `json:"draft"`
		Prerelease bool   `json:"prerelease"`
		Assets     []struct {
			Name   string `json:"name"`
			URL    string `json:"browser_download_url"`
			Size   int64  `json:"size"`
			Digest string `json:"digest"`
		} `json:"assets"`
	}
	if err := json.Unmarshal(data, &list); err != nil {
		return nil, fmt.Errorf("GitHub: %w", err)
	}
	var best *Release
	have := current
	for _, r := range list {
		v, ok := strings.CutPrefix(r.Tag, "v")
		if !ok || r.Draft || r.Prerelease && !strings.HasSuffix(current, "-beta") || !newer(v, have) || !strings.HasPrefix(r.Page, pages) {
			continue
		}
		for _, a := range r.Assets {
			sum, ok := strings.CutPrefix(a.Digest, "sha256:")
			if a.Name == assetName(v) && ok && len(sum) == 64 && a.Size > 0 && strings.HasPrefix(a.URL, pages+"download/") {
				best, have = &Release{Version: v, Page: r.Page, Asset: sdcpp.Asset{URL: a.URL, SHA256: sum, Size: a.Size}}, v
			}
		}
	}
	return best, nil
}

// Hooks are what the program does around the swap.
type Hooks struct {
	Busy    func() bool       // a picture, a video or another download is being made
	Stop    func()            // stops the engine, which runs from the folder that is replaced
	Restart func(fail string) // starts the program again; it does not return when that works
}

// Start downloads and installs the found version in the background.
func (u *Updater) Start(h Hooks) error {
	u.mu.Lock()
	defer u.mu.Unlock()
	switch {
	case !u.supported:
		return errors.New("this copy cannot update itself: download the new version from its page")
	case u.found == nil:
		return errors.New("there is no newer version")
	case u.state != "idle" && u.state != "failed":
		return errors.New("the update is running already")
	}
	u.down.Begin(u.found.Asset.Size)
	u.state, u.err = "downloading", ""
	go u.run(*u.found, h)
	return nil
}

func (u *Updater) set(state string) { u.mu.Lock(); u.state = state; u.mu.Unlock() }

func (u *Updater) run(r Release, h Hooks) {
	fail := func(err error) {
		fmt.Fprintln(os.Stderr, "update failed, this version stays:", err)
		u.mu.Lock()
		u.state, u.err = "failed", err.Error()
		u.mu.Unlock()
	}
	fmt.Printf("update: downloading FrugalSDCPP %s\n", r.Version)
	fresh, err := u.prepare(r)
	if err != nil {
		fail(err)
		return
	}
	u.set("waiting")
	for quiet := 0; quiet < 5; quiet++ { // a page that ordered several pictures sends them one after another
		if h.Busy() {
			quiet = -1
		}
		time.Sleep(time.Second)
	}
	u.set("installing")
	h.Stop()
	time.Sleep(time.Second) // Windows frees the files of a stopped program a moment later
	reason := ""
	if err := swap(u.Home, filepath.Base(u.Exe), fresh, r.Version, 10*time.Second); err != nil {
		reason = err.Error()
		fmt.Fprintln(os.Stderr, "update failed, this version stays:", err)
	} else {
		fmt.Printf("updated to FrugalSDCPP %s; the files of %s are in %s\n", r.Version, version.Version, filepath.Join(u.Home, previousDir))
	}
	h.Restart(reason)
	fail(errors.New("the program could not start again: close it and start it by hand"))
}

// prepare downloads, checks and unpacks r and tries whether its program starts on this PC. It returns the new folder.
func (u *Updater) prepare(r Release) (string, error) {
	work := filepath.Join(u.Home, workDir)
	if err := os.MkdirAll(work, 0o755); err != nil {
		return "", err
	}
	archive := filepath.Join(work, filepath.Base(r.Asset.URL))
	if err := u.down.Do(func() error { return u.down.Get(context.Background(), r.Asset, archive) }); err != nil {
		return "", err
	}
	u.set("unpacking")
	fresh := filepath.Join(work, "new")
	if err := os.RemoveAll(fresh); err != nil {
		return "", err
	}
	if err := unpack(archive, fresh); err != nil {
		_ = os.RemoveAll(fresh)
		return "", fmt.Errorf("%s: %w", filepath.Base(archive), err)
	}
	_ = os.Remove(archive)
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	out, err := exec.CommandContext(ctx, filepath.Join(fresh, programName()), "version").Output()
	if got := strings.TrimSpace(string(out)); err != nil || got != r.Version {
		_ = os.RemoveAll(fresh)
		return "", fmt.Errorf("the new version does not start on this PC (%q, %v)", got, err)
	}
	return fresh, nil
}

// programName is the program's file in the archive; a person may have renamed the one in use.
func programName() string {
	if runtime.GOOS == "windows" {
		return "FrugalSDCPP.exe"
	}
	return "FrugalSDCPP"
}
