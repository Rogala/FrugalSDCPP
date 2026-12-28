package output

import (
	"bytes"
	"encoding/binary"
	"errors"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"os"
	"path"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

// The gallery: the pictures already in the output folder, for people who open the program from another PC and cannot
// reach that folder (user, 2026-12-24). It only reads, and only .png and .mp4 files in the folder and its day folders.

// Picture is one saved picture.
type Picture struct {
	File       string    `json:"file"` // "2026-12-24/00001-create-42.png", below the output folder
	Time       time.Time `json:"time"`
	Width      int       `json:"width"`
	Height     int       `json:"height"`
	Parameters string    `json:"parameters"` // the text Save put into the file; "" in a picture from elsewhere
}

// Day is one folder of pictures: "2026-12-24", or "." for pictures that lie in the output folder itself.
type Day struct {
	Day   string    `json:"day"`
	Count int       `json:"count"`
	Cover string    `json:"cover"` // its last picture
	Time  time.Time `json:"time"`  // of the cover
}

func isPicture(e os.DirEntry) bool {
	return e.Type().IsRegular() && (strings.EqualFold(filepath.Ext(e.Name()), ".png") || IsVideo(e.Name()))
}

// IsVideo: the file is an enlarged video (SaveVideo).
func IsVideo(name string) bool { return strings.EqualFold(path.Ext(name), ".mp4") }

// Days returns the folders with pictures, the newest day first. It only counts the files, so years of them are quick.
func (s *Saver) Days() []Day {
	days := []Day{}
	add := func(sub string) (dirs []string) {
		entries, _ := os.ReadDir(filepath.Join(s.Dir, sub)) // sorted by name, so by number
		d := Day{Day: sub}
		for _, e := range entries {
			if e.IsDir() {
				dirs = append(dirs, e.Name())
			} else if isPicture(e) {
				d.Count++
				d.Cover = path.Join(sub, e.Name())
			}
		}
		if d.Count > 0 {
			if info, err := os.Stat(filepath.Join(s.Dir, filepath.FromSlash(d.Cover))); err == nil {
				d.Time = info.ModTime()
			}
			days = append(days, d)
		}
		return dirs
	}
	for _, d := range add(".") {
		add(d)
	}
	sort.Slice(days, func(i, j int) bool { return days[i].Day > days[j].Day })
	return days
}

// List returns up to limit pictures from the offset-th on, the newest first, and how many there are. day: only those of
// one folder that Days gave; "": all.
func (s *Saver) List(day string, offset, limit int) ([]Picture, int) {
	var all []Picture
	add := func(sub string) (dirs []string) {
		entries, _ := os.ReadDir(filepath.Join(s.Dir, sub))
		for _, e := range entries {
			if e.IsDir() {
				dirs = append(dirs, e.Name())
				continue
			}
			if !isPicture(e) || day != "" && sub != day {
				continue
			}
			if info, err := e.Info(); err == nil {
				all = append(all, Picture{File: path.Join(sub, e.Name()), Time: info.ModTime()})
			}
		}
		return dirs
	}
	for _, d := range add(".") {
		if day == "" || d == day {
			add(d)
		}
	}
	sort.Slice(all, func(i, j int) bool {
		if !all[i].Time.Equal(all[j].Time) {
			return all[i].Time.After(all[j].Time)
		}
		return all[i].File > all[j].File
	})
	total := len(all)
	offset = min(max(offset, 0), total)
	page := all[offset:min(offset+max(limit, 0), total)]
	for i := range page {
		if f, err := s.Open(page[i].File); err == nil {
			page[i].Width, page[i].Height, page[i].Parameters = readHead(f)
			f.Close()
		}
	}
	return page, total
}

// Open opens a picture by the name List gave. Nothing outside the output folder can be opened, also not by a link.
func (s *Saver) Open(name string) (*os.File, error) {
	if !filepath.IsLocal(filepath.FromSlash(name)) || !strings.EqualFold(path.Ext(name), ".png") && !IsVideo(name) {
		return nil, os.ErrNotExist
	}
	root, err := os.OpenRoot(s.Dir)
	if err != nil {
		return nil, err
	}
	defer root.Close()
	f, err := root.Open(filepath.FromSlash(name))
	if err != nil {
		return nil, err
	}
	if info, err := f.Stat(); err != nil || !info.Mode().IsRegular() {
		f.Close()
		return nil, os.ErrNotExist
	}
	return f, nil
}

// readHead reads the size and the "parameters" text, which stand before the picture data.
func readHead(r io.ReadSeeker) (w, h int, params string) {
	sig := make([]byte, 8)
	if _, err := io.ReadFull(r, sig); err != nil || !bytes.Equal(sig, pngSig) {
		return
	}
	for {
		var head [8]byte
		if _, err := io.ReadFull(r, head[:]); err != nil {
			return
		}
		n, kind := int64(binary.BigEndian.Uint32(head[:4])), string(head[4:])
		if kind == "IDAT" || kind == "IEND" {
			return
		}
		if (kind != "IHDR" && kind != "iTXt" && kind != "tEXt") || n > 1<<20 {
			if _, err := r.Seek(n+4, io.SeekCurrent); err != nil {
				return
			}
			continue
		}
		data := make([]byte, n+4) // and the CRC
		if _, err := io.ReadFull(r, data); err != nil {
			return
		}
		data = data[:n]
		if kind == "IHDR" && n >= 8 {
			w, h = int(binary.BigEndian.Uint32(data)), int(binary.BigEndian.Uint32(data[4:]))
			continue
		}
		key, rest, ok := bytes.Cut(data, []byte{0})
		if !ok || string(key) != "parameters" {
			continue
		}
		if kind == "iTXt" {
			if len(rest) < 2 || rest[0] != 0 { // compressed: not written by us
				continue
			}
			parts := bytes.SplitN(rest[2:], []byte{0}, 3) // language, translated keyword, text
			if len(parts) < 3 {
				continue
			}
			rest = parts[2]
		}
		if params == "" { // ours stands first; a raw picture of the engine saved through the API has its own after it
			params = string(rest)
		}
	}
}

var thumbSlots = make(chan struct{}, 2) // a page full of thumbnails must not take the processor from the engine

// Thumb writes a small JPEG of the picture, side pixels at most.
func (s *Saver) Thumb(w io.Writer, name string, side int) error {
	thumbSlots <- struct{}{}
	defer func() { <-thumbSlots }()
	f, err := s.Open(name)
	if err != nil {
		return err
	}
	defer f.Close()
	c, err := png.DecodeConfig(f)
	if err != nil {
		return err
	}
	if c.Width < 1 || c.Height < 1 || c.Width*c.Height > 64<<20 {
		return errors.New("the picture is too large for a thumbnail")
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return err
	}
	img, err := png.Decode(f)
	if err != nil {
		return err
	}
	return jpeg.Encode(w, shrink(img, side), &jpeg.Options{Quality: 82})
}

// shrink averages the pixels that fall into each pixel of the smaller picture.
func shrink(img image.Image, side int) image.Image {
	b := img.Bounds()
	long := max(b.Dx(), b.Dy())
	if long <= side {
		return img
	}
	w, h := max(1, b.Dx()*side/long), max(1, b.Dy()*side/long)
	out := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		y0, y1 := b.Min.Y+y*b.Dy()/h, b.Min.Y+(y+1)*b.Dy()/h
		for x := 0; x < w; x++ {
			x0, x1 := b.Min.X+x*b.Dx()/w, b.Min.X+(x+1)*b.Dx()/w
			var r, g, bl, n uint32
			for sy := y0; sy < y1; sy++ {
				for sx := x0; sx < x1; sx++ {
					cr, cg, cb, _ := img.At(sx, sy).RGBA()
					r, g, bl, n = r+cr>>8, g+cg>>8, bl+cb>>8, n+1
				}
			}
			out.SetRGBA(x, y, color.RGBA{uint8(r / n), uint8(g / n), uint8(bl / n), 255})
		}
	}
	return out
}
