// Package output saves finished pictures: outputs/<date>/<number>-<mode>-<seed>.png, with the generation
// parameters inside the PNG as a "parameters" text chunk (the key A1111, Fooocus and ComfyUI readers look for).
package output

import (
	"bytes"
	"encoding/binary"
	"errors"
	"fmt"
	"hash/crc32"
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
// mode and seed only make the file name readable.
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
	name := fmt.Sprintf("%05d-%s-%d.png", next, safe(mode), seed)
	path := filepath.Join(dir, name)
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
