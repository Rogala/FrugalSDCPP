// Package console shows in the program's window what the engine is doing: the steps with their speed and the time left,
// then how long each part took. It reads the engine's own log, so the engine itself is not touched.
package console

import (
	"fmt"
	"io"
	"os"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

type message struct {
	text string
	bar  bool // the next message is written over it
}

var (
	queue = make(chan message, 256)
	quiet atomic.Bool
	stops atomic.Int64
)

func init() {
	fi, err := os.Stdout.Stat()
	go show(os.Stdout, queue, err == nil && fi.Mode()&os.ModeCharDevice != 0)
}

// send never waits: text selected with the mouse stops the output of a Windows console, and the program must go on.
func send(m message) {
	select {
	case queue <- m:
	default:
	}
}

// Line prints a line.
func Line(format string, a ...any) { send(message{text: fmt.Sprintf(format, a...)}) }

// Bar draws a bar over the one before.
func Bar(done, total int, speed, left string) {
	send(message{text: bar(done, total, speed, left), bar: true})
}

// Job prints the first line of a job.
func Job(format string, a ...any) {
	Line("\n%s  %s", time.Now().Format("15:04:05"), fmt.Sprintf(format, a...))
}

// Stopped is the last line of a job that was stopped: the engine says nothing about it.
func Stopped() {
	stops.Add(1)
	Line("  stopped")
}

// held are the engine's errors of the running job. It gets over many of them by itself (a buffer that does not fit is
// asked for again in smaller parts), so they are shown only when the job fails.
var held struct {
	mu    sync.Mutex
	lines []string
	job   string // the last one that failed
}

func hold(line string) {
	held.mu.Lock()
	defer held.mu.Unlock()
	if len(held.lines) < 20 {
		held.lines = append(held.lines, line)
	}
}

// release empties the held errors, and shows them when the job failed.
func release(failed bool) {
	held.mu.Lock()
	defer held.mu.Unlock()
	for _, l := range held.lines {
		if failed {
			Line("  error: %s", l)
		}
	}
	held.lines = nil
}

// Failed ends a job that failed; asked about the same job again it says nothing more.
func Failed(job, why string) {
	held.mu.Lock()
	again := held.job == job
	held.job = job
	held.mu.Unlock()
	if again {
		return
	}
	release(true)
	Line("  failed: %s", why)
	stops.Add(1)
}

// Quiet hides the engine's own lines: a video that is enlarged is hundreds of small jobs, the caller shows its frames.
func Quiet(on bool) { quiet.Store(on) }

// show writes the messages. Bars are only for a window: in a file or in the log of a container they would be noise.
func show(w io.Writer, in <-chan message, window bool) {
	width := 0
	for m := range in {
		if m.bar && !window {
			continue
		}
		pad := strings.Repeat(" ", max(0, width-len(m.text)))
		switch {
		case m.bar:
			fmt.Fprint(w, "\r", m.text, pad)
			width = len(m.text)
		case width > 0:
			fmt.Fprint(w, "\r", strings.Repeat(" ", width), "\r", m.text, "\n")
			width = 0
		default:
			fmt.Fprintln(w, m.text)
		}
	}
}

func bar(done, total int, speed, left string) string {
	const size = 30
	n := size * min(done, total) / max(1, total)
	s := fmt.Sprintf("  [%s%s] %d/%d  %s", strings.Repeat("#", n), strings.Repeat("-", size-n), done, total, speed)
	if left != "" {
		s += "  " + left + " left"
	}
	return s
}

// Follow reads the engine's log from the byte at on until the engine is gone.
func Follow(path string, at int64, gone <-chan struct{}) {
	f, err := os.Open(path)
	if err != nil {
		return
	}
	defer f.Close()
	if _, err := f.Seek(at, io.SeekStart); err != nil {
		return
	}
	r := reader{out: send}
	buf := make([]byte, 32<<10)
	for last := false; ; {
		n, _ := f.Read(buf)
		r.add(buf[:n])
		if n > 0 {
			continue
		}
		if last {
			release(true) // it went out during a job, or was closed
			return
		}
		select {
		case <-gone:
			last = true
		case <-time.After(200 * time.Millisecond):
		}
	}
}

var (
	barLine   = regexp.MustCompile(`\|\s*(\d+)/(\d+) - +([\d.]+ ?[A-Za-z/]+)(?: - ETA ([\d:]+))?`)
	startLine = regexp.MustCompile(`^\[I\] sampling started: .*\bsteps=(\d+)`)
	doneLine  = regexp.MustCompile(`^\[I\] (.+) completed in ([\d.]+) (m?s)\b`)
	names     = map[string]string{"encode_prompt": "text", "vae_encode": "input picture", "sample": "steps", "vae_decode": "VAE", "upscale": "upscale"}
)

type reader struct {
	out    func(message)
	speed  string   // of the last bar
	steps  []string // the speed of each pass
	rest   string
	stops  int64
	parts  bool // it was said that the engine works in smaller parts
	inside bool // the steps are being made
	order  []string
	took   map[string]float64
}

func (r *reader) add(b []byte) {
	r.rest += string(b)
	for {
		i := strings.IndexAny(r.rest, "\r\n")
		if i < 0 {
			return
		}
		line := r.rest[:i]
		r.rest = r.rest[i+1:]
		if m, ok := r.line(line); ok && !quiet.Load() {
			r.out(m)
		}
	}
}

// line turns a line of the log into what the window shows; most lines are not shown.
func (r *reader) line(s string) (message, bool) {
	if n := stops.Load(); n != r.stops { // a job that was stopped leaves its times behind
		*r = reader{out: r.out, rest: r.rest, stops: n}
	}
	if m := startLine.FindStringSubmatch(s); m != nil {
		r.inside = true
		total, _ := strconv.Atoi(m[1])
		return message{text: bar(0, total, "first step", ""), bar: true}, true
	}
	if m := barLine.FindStringSubmatch(s); m != nil {
		done, _ := strconv.Atoi(m[1])
		total, _ := strconv.Atoi(m[2])
		if strings.HasSuffix(m[3], "B/s") {
			if r.inside { // with little memory the model is read again at every step: the steps stay in sight
				return message{}, false
			}
			m[3] += "  loading the model"
		} else {
			release(false) // it went on
			r.speed = m[3]
		}
		return message{text: bar(done, total, m[3], m[4]), bar: true}, true
	}
	if strings.HasPrefix(s, "[E]") {
		text, _, _ := strings.Cut(strings.TrimSpace(s[3:]), " --- ")
		hold(text)
		return message{}, false
	}
	if strings.Contains(s, "retrying device allocation") && !r.parts {
		r.parts = true
		return message{text: "  little graphics memory: the engine goes on in smaller parts, slower"}, true
	}
	m := doneLine.FindStringSubmatch(s)
	if m == nil {
		return message{}, false
	}
	t, _ := strconv.ParseFloat(m[2], 64)
	if m[3] == "ms" {
		t /= 1000
	}
	if m[1] != "DGL execution" {
		if name := names[m[1]]; name != "" {
			if name == "steps" { // the VAE has a bar too when it works in parts
				r.steps, r.inside = append(r.steps, r.speed), false
			}
			if r.took == nil {
				r.took = map[string]float64{}
			}
			if _, ok := r.took[name]; !ok {
				r.order = append(r.order, name)
			}
			r.took[name] += t
		}
		return message{}, false
	}
	release(false)
	r.parts = false
	var parts []string
	rest := t
	for _, name := range r.order {
		rest -= r.took[name]
		if r.took[name] < 0.05 { // the same prompt again: the engine keeps its result
			continue
		}
		part := fmt.Sprintf("%s %.1f s", name, r.took[name])
		if name == "steps" && len(r.steps) > 0 { // a video made in two passes has two speeds
			part += " (" + strings.Join(r.steps, ", then ") + ")"
		}
		parts = append(parts, part)
	}
	r.order, r.took, r.steps = nil, nil, nil
	if len(parts) > 0 && rest >= 1 { // reading the files, the upscaler of a video, its sound
		parts = append(parts, fmt.Sprintf("the rest %.1f s", rest))
	}
	text := fmt.Sprintf("  done in %.1f s", t)
	if len(parts) > 0 {
		text += ": " + strings.Join(parts, ", ")
	}
	return message{text: text}, true
}
