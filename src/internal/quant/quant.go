// Package quant runs the converter for the UI's Quantization tab: one job at a time in the background, with its
// progress, log and result, and lists the model files it can read.
package quant

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path"
	"path/filepath"
	"regexp"
	"runtime/debug"
	"sort"
	"strings"
	"sync"
	"time"

	"frugalsdcpp/internal/convert"
	"frugalsdcpp/internal/engine"
)

// File is a model file in one of the model folders.
type File struct {
	Kind   string  `json:"kind"`           // the folder kind: diffusion_models, text_encoders, ...
	Name   string  `json:"name"`           // file name inside it
	Path   string  `json:"path,omitempty"` // the full path of a file outside the model folders (Outside)
	SizeGB float64 `json:"size_gb"`
	Format string  `json:"format"` // bf16, fp8, int8, mixed, int4, ...
	Layers int     `json:"layers"`
	Arch   string  `json:"arch"` // the same for all files of one architecture (convert.Summary.Arch)
	Ours   bool    `json:"ours"` // written by FrugalSDCPP (its metadata says so)
	// Out is the converted size in GB per mode (int8, mixed, int4); empty when the file cannot be a source.
	Out map[string]float64 `json:"out,omitempty"`
}

// List reads the headers of the .safetensors files in dirs.
func List(dirs engine.Dirs) []File {
	var out []File
	for kind, names := range dirs.List() {
		if kind == "loras" || kind == "vae" {
			continue // LoRAs and VAEs are small and stay as they are
		}
		for _, name := range names {
			p, err := dirs.Find(kind, name)
			if err != nil {
				continue
			}
			info, err := os.Stat(p)
			if err != nil {
				continue
			}
			f := File{Kind: kind, Name: name, SizeGB: math.Round(float64(info.Size())/1e7) / 100}
			f.Ours = strings.Contains(name, "_sdengine_")
			h := readHeader(p, info)
			f.Format, f.Layers, f.Arch, f.Out = h.Format, h.Layers, h.Arch, h.Out
			out = append(out, f)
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
	time time.Time
}

func readHeader(p string, info os.FileInfo) File {
	key := headerKey{p, info.Size(), info.ModTime()}
	if f, ok := headers.Load(key); ok {
		return f.(File)
	}
	s, err := convert.Describe(p)
	if err != nil {
		return File{Format: "unreadable"} // not kept: the file may still be copied
	}
	f := File{Kind: kindOf(p), Format: s.Format, Layers: s.Layers, Arch: s.Arch}
	if sizes, err := convert.OutputSizes(p); err == nil {
		f.Out = map[string]float64{}
		for m, n := range sizes {
			f.Out[string(m)] = math.Round(float64(n)/1e7) / 100
		}
	}
	headers.Store(key, f)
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
