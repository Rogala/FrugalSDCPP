// Package output saves finished pictures: outputs/<date>/<number>-<model>-<size>-seed<seed>.png, with the generation
// parameters inside the PNG as a "parameters" text chunk (the key A1111, Fooocus and ComfyUI readers look for).
package output

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"strconv"
	"strings"
	"sync"
	"time"
)

var pngSig = []byte("\x89PNG\r\n\x1a\n")

// Saver writes into one folder; one Saver at a time picks the numbers.
type Saver struct {
	Dir string
	mu  sync.Mutex
}

var numbered = regexp.MustCompile(`^(\d{5})-`)

// Save writes png (a PNG file) with params embedded and returns the path it wrote.
// params, mode and seed also make the file name readable, see name.
func (s *Saver) Save(png []byte, params, mode string, seed int64, now time.Time) (string, error) {
	if !bytes.HasPrefix(png, pngSig) {
		return "", errors.New("not a PNG picture")
	}
	data, err := withText(png, "parameters", params)
	if err != nil {
		return "", err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	path, err := s.next(name(params, mode, seed), ".png", now)
	if err != nil {
		return "", err
	}
	// O_EXCL: never overwrite, even if another program wrote the same name meanwhile.
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return "", err
	}
	if _, err := f.Write(data); err != nil {
		f.Close()
		os.Remove(path)
		return "", err
	}
	return path, f.Close()
}

// SaveVideo copies a finished MP4 into the folder and returns the path it wrote. params only name the file: they are in it already.
func (s *Saver) SaveVideo(file, params, mode string, seed int64, now time.Time) (string, error) {
	in, err := os.Open(file)
	if err != nil {
		return "", err
	}
	defer in.Close()
	s.mu.Lock()
	defer s.mu.Unlock()
	path, err := s.next(name(params, mode, seed), ".mp4", now)
	if err != nil {
		return "", err
	}
	f, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return "", err
	}
	_, err = io.Copy(f, in)
	if err = errors.Join(err, f.Close()); err != nil {
		os.Remove(path)
		return "", err
	}
	return path, nil
}

// next makes the folder of the day and gives the name of the next file in it.
func (s *Saver) next(name, ext string, now time.Time) (string, error) {
	dir := filepath.Join(s.Dir, now.Format("2006-01-02"))
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", err
	}
	next := 1
	list, _ := os.ReadDir(dir)
	for _, f := range list {
		if m := numbered.FindStringSubmatch(f.Name()); m != nil {
			if n, _ := strconv.Atoi(m[1]); n >= next {
				next = n + 1
			}
		}
	}
	return filepath.Join(dir, fmt.Sprintf("%05d-%s%s", next, name, ext)), nil
}

var (
	fieldsLine = regexp.MustCompile(`(?:^|\n)((?:Steps|Size): [^\n]*)\s*$`) // the last line of the parameters; the prompt is above it
	field      = regexp.MustCompile(`(?:^|, )(Model|Upscaler|Size|Frames|FPS): (.*?)(?:, [A-Z][A-Za-z ]*: |$)`)
	notInName  = regexp.MustCompile(`[^A-Za-z0-9._]+`)
	noise      = regexp.MustCompile(`(?i)_fsdcpp|[_-](high|low)[_-]?noise`) // our tag, and the half of a model in two files
)

// name says what made the file (user, 2027-01-01: "00007-video-4.mp4" told nothing): the model, the size, the length of a
// video, the mode where it is not plain, the seed: ltx-2.5-22b-distilled_int8-1280x704-5s-seed4. Without a model, mode and seed.
func name(params, mode string, seed int64) string {
	get := map[string]string{}
	if m := fieldsLine.FindStringSubmatch(params); m != nil {
		for rest := m[1]; ; {
			at := field.FindStringSubmatchIndex(rest)
			if at == nil {
				break
			}
			get[rest[at[2]:at[3]]] = rest[at[4]:at[5]]
			rest = rest[at[5]:]
		}
	}
	model, mode := get["Model"], safe(mode)
	if model == "" {
		model = get["Upscaler"]
	}
	if model = strings.Trim(notInName.ReplaceAllString(noise.ReplaceAllString(model, ""), "-"), "-._"); len(model) > 60 {
		model = strings.Trim(model[:60], "-._")
	}
	if model == "" {
		return fmt.Sprintf("%s-%d", mode, seed)
	}
	parts := []string{model}
	if size := get["Size"]; size != "" {
		parts = append(parts, notInName.ReplaceAllString(size, ""))
	}
	frames, _ := strconv.ParseFloat(get["Frames"], 64)
	if fps, _ := strconv.ParseFloat(get["FPS"], 64); frames > 1 && fps > 0 {
		parts = append(parts, strconv.FormatFloat(math.Round(frames/fps*10)/10, 'f', -1, 64)+"s")
	}
	if mode != "create" && mode != "video" {
		parts = append(parts, mode)
	}
	return strings.Join(append(parts, fmt.Sprintf("seed%d", seed)), "-")
}

var unsafeChars = regexp.MustCompile(`[^a-z0-9]+`)

func safe(s string) string {
	s = unsafeChars.ReplaceAllString(strings.ToLower(s), "")
	if s == "" {
		return "image"
	}
	return s
}

// withText inserts an iTXt chunk (UTF-8, so prompts in any language survive) right after IHDR.
func withText(png []byte, key, text string) ([]byte, error) {
	const ihdrEnd = 8 + 4 + 4 + 13 + 4 // signature, IHDR length, type, data, CRC
	if len(png) < ihdrEnd || string(png[12:16]) != "IHDR" {
		return nil, errors.New("PNG without IHDR")
	}
	var body bytes.Buffer
	body.WriteString(key)
	body.Write([]byte{0, 0, 0}) // keyword end, not compressed, compression method
	body.WriteByte(0)           // no language tag
	body.WriteByte(0)           // no translated keyword
	body.WriteString(text)
	var chunk bytes.Buffer
	_ = binary.Write(&chunk, binary.BigEndian, uint32(body.Len()))
	typed := append([]byte("iTXt"), body.Bytes()...)
	chunk.Write(typed)
	_ = binary.Write(&chunk, binary.BigEndian, crc32.ChecksumIEEE(typed))
	out := make([]byte, 0, len(png)+chunk.Len())
	out = append(out, png[:ihdrEnd]...)
	out = append(out, chunk.Bytes()...)
	return append(out, png[ihdrEnd:]...), nil
}
