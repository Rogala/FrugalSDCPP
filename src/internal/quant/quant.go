// Package quant runs the converter for the UI's Quantization tab: one job at a time in the background, with its
// progress, log and result, and lists the model files it can read.
package quant

import (
	"bytes"
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"sort"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"frugalsdcpp/internal/convert"
	"frugalsdcpp/internal/engine"
	st "frugalsdcpp/internal/safetensors"
	"frugalsdcpp/internal/upscale"
)

// File is a model file in one of the model folders.
type File struct {
	Kind   string  `json:"kind"`           // the folder kind: diffusion_models, text_encoders, ...
	Name   string  `json:"name"`           // file name inside it
	Path   string  `json:"path,omitempty"` // the full path of a file outside the model folders (Outside)
	SizeGB float64 `json:"size_gb"`
	Format string  `json:"format"` // bf16, fp8, int8, mixed, int4, ...
	Layers int     `json:"layers"`
	Arch   string  `json:"arch"`            // the same for all files of one architecture (convert.Summary.Arch)
	Parts  int     `json:"parts,omitempty"` // a model in several files: how many; the engine cannot read it as it is
	Sign   string  `json:"sign"`            // finds the file in the model rules (convert.Summary.Sign)
	// Shapes and Mark tell apart models of one sign (convert.Summary).
	Shapes map[string][]int64 `json:"shapes,omitempty"`
	Mark   []float64          `json:"mark,omitempty"`
	Ours   bool               `json:"ours"` // written by FrugalSDCPP (its metadata says so)
	// Out is the converted size in GB per mode (int8, mixed, int4); empty when the file cannot be a source.
	Out map[string]float64 `json:"out,omitempty"`
	// Print finds a LoRA in the model rules whatever its name (loraPrint); LoRAs have nothing else here.
	Print string `json:"print,omitempty"`
	// Upscale: the file belongs to Upscale and makes no pictures by itself (SeedVR2, RelayVSR and their VAEs, see upscale.Kind).
	Upscale string `json:"upscale,omitempty"`
}

// printBytes of the middle and of the end of a LoRA's weights are hashed: another name or other metadata change nothing.
// The end alone is not enough: anima-turbo-lora-v0.2 ends with a layer of zeros, and so may any LoRA.
const printBytes = 64 << 10

var prints sync.Map // headerKey -> string

func loraPrint(p string, info os.FileInfo) string {
	key := headerKey{p, info.Size(), info.ModTime().UnixNano()}
	if v, ok := prints.Load(key); ok {
		return v.(string)
	}
	f, err := os.Open(p)
	if err != nil {
		return ""
	}
	defer f.Close()
	var n [8]byte // the length of the safetensors header, the weights start after it
	if _, err := f.ReadAt(n[:], 0); err != nil {
		return ""
	}
	start := int64(binary.LittleEndian.Uint64(n[:])) + 8
	if start < 8 || start >= info.Size() {
		return ""
	}
	var b []byte
	for _, at := range []int64{start + (info.Size()-start)/2, max(start, info.Size()-printBytes)} {
		part, err := io.ReadAll(io.NewSectionReader(f, at, printBytes))
		if err != nil {
			return ""
		}
		b = append(b, part...)
	}
	v := "" // nothing but zeros tells nothing
	if len(bytes.Trim(b, "\x00")) > 0 {
		sum := sha256.Sum256(b)
		v = hex.EncodeToString(sum[:])[:16]
	}
	prints.Store(key, v)
	return v
}

// CacheFile keeps what was read from the files between runs; empty: only in memory. A big library on a hard disk is read
// for a minute and more after each start without it.
var CacheFile string

// program is this very build of the program: another one may find more in the same files, so it reads them anew. A version
// number raised by hand was forgotten once, and the Video tab had no model (user, 2026-12-25).
var program = sync.OnceValue(func() string {
	exe, err := os.Executable()
	if err != nil {
		return ""
	}
	info, err := os.Stat(exe)
	if err != nil {
		return ""
	}
	return fmt.Sprintf("%d-%d", info.Size(), info.ModTime().UnixNano())
})

type cached struct {
	Path string    `json:"path"`
	Size int64     `json:"size"`
	Time time.Time `json:"time"`
	File File      `json:"file"`
}
type cacheData struct {
	Program string   `json:"program"`
	Files   []cached `json:"files"`
}

var (
	cacheOnce  sync.Once
	cacheMu    sync.Mutex
	cacheDirty atomic.Bool
)

func loadCache() {
	b, err := os.ReadFile(CacheFile)
	var c cacheData
	if err != nil || json.Unmarshal(b, &c) != nil || c.Program != program() {
		return
	}
	for _, f := range c.Files {
		headers.Store(headerKey{f.Path, f.Size, f.Time.UnixNano()}, f.File)
	}
}

// saveCache writes the files that still are as they were read. A failure costs only time at the next start.
func saveCache() {
	cacheMu.Lock()
	defer cacheMu.Unlock()
	c := cacheData{Program: program()}
	headers.Range(func(k, v any) bool {
		key := k.(headerKey)
		if info, err := os.Stat(key.path); err == nil && info.Size() == key.size && info.ModTime().UnixNano() == key.time {
			c.Files = append(c.Files, cached{key.path, key.size, info.ModTime(), v.(File)})
		}
		return true
	})
	b, err := json.Marshal(c)
	if err != nil {
		return
	}
	_ = os.MkdirAll(filepath.Dir(CacheFile), 0o755)
	if tmp := CacheFile + ".tmp"; os.WriteFile(tmp, b, 0o644) == nil {
		_ = os.Rename(tmp, CacheFile)
	}
}

// List reads the headers of the .safetensors files in dirs.
func List(dirs engine.Dirs) []File {
	if CacheFile != "" {
		cacheOnce.Do(loadCache)
		defer func() {
			if cacheDirty.Swap(false) {
				saveCache()
			}
		}()
	}
	type item struct{ kind, name string }
	var items []item
	for kind, names := range dirs.List() {
		if kind == "upscale_models" { // small, they stay as they are
			continue
		}
		for _, name := range names {
			items = append(items, item{kind, name})
		}
	}
	// A big library is read by several at once: 130 files take most of a minute one by one on a hard disk.
	found := make([]*File, len(items))
	var wg sync.WaitGroup
	slots := make(chan struct{}, 8)
	for i, it := range items {
		wg.Add(1)
		slots <- struct{}{}
		go func() {
			defer func() { <-slots; wg.Done() }()
			p, err := dirs.Find(it.kind, it.name)
			if err != nil {
				return
			}
			info, err := os.Stat(p)
			if err != nil {
				return
			}
			f := File{Kind: it.kind, Name: it.name, SizeGB: math.Round(float64(engine.SizeOf(p))/1e7) / 100}
			_, f.Parts = st.Part(p)
			if it.kind == "loras" { // small, they stay as they are
				f.Print = loraPrint(p, info)
				found[i] = &f
				return
			}
			f.Ours = isOurs(it.name)
			h := readHeader(p, info)
			f.Format, f.Layers, f.Arch, f.Sign, f.Shapes, f.Mark, f.Out, f.Upscale = h.Format, h.Layers, h.Arch, h.Sign, h.Shapes, h.Mark, h.Out, h.Upscale
			if it.kind == "vae" || it.kind == "latent_upscale_models" {
				f.Out = nil // small, it stays as it is: listed for its sign
			}
			found[i] = &f
		}()
	}
	wg.Wait()
	var out []File
	for _, f := range found {
		if f != nil {
			out = append(out, *f)
		}
	}
	sort.Slice(out, func(i, j int) bool {
		if out[i].Kind != out[j].Kind {
			return out[i].Kind < out[j].Kind
		}
		return out[i].Name < out[j].Name
	})
	return out
}

// headers keeps what was read from each file, so a large collection is read once, not every time a list opens.
var headers sync.Map // headerKey -> File

type headerKey struct {
	path string
	size int64
	time int64
}

func readHeader(p string, info os.FileInfo) File {
	key := headerKey{p, info.Size(), info.ModTime().UnixNano()}
	if f, ok := headers.Load(key); ok {
		return f.(File)
	}
	s, err := convert.Describe(p)
	if err != nil {
		return File{Format: "unreadable"} // not kept: the file may still be copied
	}
	f := File{Kind: kindOf(p), Format: s.Format, Layers: s.Layers, Arch: s.Arch, Sign: s.Sign, Shapes: s.Shapes, Mark: s.Mark, Upscale: upscale.Kind(p)}
	if sizes, err := convert.OutputSizes(p); err == nil {
		f.Out = map[string]float64{}
		for m, n := range sizes {
			f.Out[string(m)] = math.Round(float64(n)/1e7) / 100
		}
	}
	headers.Store(key, f)
	cacheDirty.Store(true)
	return f
}

// Job is the state of the current (or last) job.
type Job struct {
	Kind     string     `json:"kind"`  // convert, compare
	State    string     `json:"state"` // running, done, failed, canceled
	Done     float64    `json:"done"`  // 0..1
	Log      []string   `json:"log"`
	Started  time.Time  `json:"started"`
	Seconds  float64    `json:"seconds"`
	Output   string     `json:"output,omitempty"` // convert: the file written (name inside the models folder)
	Report   [][]string `json:"report,omitempty"` // compare: rows of label and value
	Error    string     `json:"error,omitempty"`
	canceled bool
}

// Runner holds one job at a time.
type Runner struct {
	mu  sync.Mutex
	job *Job
}

// Current returns a copy of the job, or nil.
func (r *Runner) Current() *Job {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.job == nil {
		return nil
	}
	j := *r.job
	j.Log = append([]string(nil), r.job.Log...)
	if j.State == "running" {
		j.Seconds = time.Since(j.Started).Seconds()
	}
	return &j
}

// Busy reports whether a job is running.
func (r *Runner) Busy() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.job != nil && r.job.State == "running"
}

// Cancel asks the running job to stop after the current layer.
func (r *Runner) Cancel() {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.job != nil && r.job.State == "running" {
		r.job.canceled = true
	}
}

func (r *Runner) begin(kind string) (*Job, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.job != nil && r.job.State == "running" {
		return nil, errors.New("a quantization job is running")
	}
	r.job = &Job{Kind: kind, State: "running", Started: time.Now()}
	return r.job, nil
}

func (r *Runner) update(f func(j *Job)) {
	r.mu.Lock()
	f(r.job)
	r.mu.Unlock()
}

func (r *Runner) logf(format string, a ...any) {
	r.update(func(j *Job) { j.Log = append(j.Log, fmt.Sprintf(format, a...)) })
}

func (r *Runner) finish(err error) {
	// The converter frees its buffers to the Go heap; give that memory back to Windows now, not minutes later,
	// because sd-server may need it for the next picture.
	debug.FreeOSMemory()
	r.update(func(j *Job) {
		j.Seconds = time.Since(j.Started).Seconds()
		switch {
		case errors.Is(err, convert.ErrCanceled):
			j.State = "canceled"
		case err != nil:
			j.State, j.Error = "failed", err.Error()
		default:
			j.State, j.Done = "done", 1
		}
	})
}

func (r *Runner) canceled() bool {
	r.mu.Lock()
	defer r.mu.Unlock()
	return r.job.canceled
}

// OutputDir is where a converted file goes: the program's own folder of this kind, wherever the source lies, so an
// original can stay on another disk. A source inside that folder keeps its sub-folder, returned as sub.
func OutputDir(dirs engine.Dirs, kind, src string) (dir, sub string, err error) {
	if kind != "diffusion_models" && kind != "text_encoders" && kind != "controlnet" || len(dirs[kind]) == 0 {
		return "", "", fmt.Errorf("no models folder %q", kind)
	}
	own := dirs[kind][0]
	if rel, err := filepath.Rel(own, filepath.Dir(src)); err == nil && filepath.IsLocal(rel) {
		return filepath.Join(own, rel), filepath.ToSlash(rel), nil
	}
	return own, "", nil
}

// ConvertRequest is one conversion; Output is a file name written into Dir.
type ConvertRequest struct {
	Source       string `json:"-"` // full path, checked by the caller
	Dir          string `json:"-"` // from OutputDir
	Sub          string `json:"-"` // the part of Dir below the models folder
	Output       string `json:"output"`
	Mode         string `json:"mode"`
	Group        int    `json:"group"`
	Exclude      string `json:"exclude"`
	CompareAfter bool   `json:"compare_after"`
}

// Convert starts a conversion in the background.
func (r *Runner) Convert(req ConvertRequest) error {
	name := filepath.Base(req.Output)
	if name != req.Output || !strings.EqualFold(filepath.Ext(name), ".safetensors") || name == filepath.Base(req.Source) {
		return fmt.Errorf("output must be a new .safetensors file name, not %q", req.Output)
	}
	dst := filepath.Join(req.Dir, name)
	if _, err := os.Stat(dst); err == nil {
		return fmt.Errorf("%s exists already; choose another name or delete it first", name)
	}
	var exclude *regexp.Regexp
	if req.Exclude != "" {
		var err error
		if exclude, err = regexp.Compile(req.Exclude); err != nil {
			return fmt.Errorf("layers kept in float: %w", err)
		}
	}
	if err := os.MkdirAll(req.Dir, 0o755); err != nil {
		return err
	}
	j, err := r.begin("convert")
	if err != nil {
		return err
	}
	j.Output = path.Join(req.Sub, name)
	go func() {
		r.logf("%s -> %s", filepath.Base(req.Source), name)
		r.logf("mode %s, group %d", req.Mode, req.Group)
		// The partial file has its own name, so a crash or a stop never leaves a file that looks finished.
		part := dst + ".part"
		stats, err := convert.Convert(req.Source, part, convert.Options{
			Mode: convert.Mode(req.Mode), Group: req.Group, Exclude: exclude,
			Log:      func(f string, a ...any) { r.logf("  "+f, a...) },
			Progress: func(done, total int64) { r.update(func(j *Job) { j.Done = 0.98 * float64(done) / float64(total) }) },
			Canceled: r.canceled,
		})
		if err == nil {
			err = os.Rename(part, dst)
		}
		if err != nil {
			os.Remove(part)
			if errors.Is(err, convert.ErrCanceled) {
				r.logf("stopped; the unfinished file was removed")
			} else {
				r.logf("failed: %v", err)
			}
			r.finish(err)
			return
		}
		r.logf("done in %s: %d int8 layers, %d int4 layers, %d tensors kept; %.2f GB -> %.2f GB",
			stats.Elapsed.Round(time.Second), stats.Int8Layers, stats.Int4Layers, stats.KeptTensors,
			float64(stats.InBytes)/1e9, float64(stats.OutBytes)/1e9)
		r.logf("saved to %s", dst)
		if req.CompareAfter {
			debug.FreeOSMemory()
			r.logf("checking the result against the source...")
			rows, err := compare(dst, req.Source, func(done, total int) bool {
				r.update(func(j *Job) { j.Done = 0.98 + 0.02*float64(done)/float64(total) })
				return !r.canceled()
			})
			if err != nil {
				r.logf("check: %v", err)
			} else {
				r.update(func(j *Job) { j.Report = rows })
				for _, row := range rows {
					r.logf("  %s: %s", row[0], row[1])
				}
			}
		}
		r.finish(nil)
	}()
	return nil
}

// Compare starts a comparison of a against the reference b in the background.
func (r *Runner) Compare(a, b string) error {
	if a == b {
		return errors.New("choose two different files")
	}
	if _, err := r.begin("compare"); err != nil {
		return err
	}
	go func() {
		r.logf("%s vs %s", filepath.Base(a), filepath.Base(b))
		rows, err := compare(a, b, func(done, total int) bool {
			r.update(func(j *Job) { j.Done = float64(done) / float64(total) })
			return !r.canceled()
		})
		if err == nil {
			r.update(func(j *Job) { j.Report = rows })
		}
		r.finish(err)
	}()
	return nil
}

func compare(a, b string, progress func(done, total int) bool) ([][]string, error) {
	diffs, err := convert.CompareProgress(a, b, nil, progress)
	if err != nil {
		return nil, err
	}
	if len(diffs) == 0 {
		return nil, errors.New("the files have no common linear layers")
	}
	var sumRel, sumCos, sumSame float64
	minCos, worst, nSame := math.Inf(1), "", 0
	for _, d := range diffs {
		sumRel += d.RelError
		sumCos += d.Cosine
		if d.Cosine < minCos {
			minCos, worst = d.Cosine, d.Module
		}
		if d.SameCodes >= 0 {
			sumSame += d.SameCodes
			nSame++
		}
	}
	n := float64(len(diffs))
	rows := [][]string{
		{"Layers compared", fmt.Sprint(len(diffs))},
		{"Mean relative error", fmt.Sprintf("%.5f", sumRel/n)},
		{"Mean cosine", fmt.Sprintf("%.6f", sumCos/n)},
		{"Worst layer", fmt.Sprintf("%s (cosine %.6f)", worst, minCos)},
	}
	if nSame > 0 {
		rows = append(rows, []string{"Identical int8 codes", fmt.Sprintf("%.2f %%", 100*sumSame/float64(nSame))})
	}
	return rows, nil
}

// isOurs tells a file made by this program by its name; files made before the
// tag became "fsdcpp" carry "sdengine".
func isOurs(name string) bool {
	return strings.Contains(name, "_fsdcpp_") || strings.Contains(name, "_sdengine_")
}
