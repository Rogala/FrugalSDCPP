// Package safetensors reads and writes safetensors files one tensor at a time,
// so that models larger than RAM can be converted.
package safetensors

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"regexp"
	"sort"
	"strconv"
)

// Tensor describes one tensor entry of a safetensors header.
type Tensor struct {
	Name   string
	DType  string
	Shape  []int64
	Offset int64 // absolute offset of the data in the file
	Size   int64 // data size in bytes
	f      *os.File
}

// Elements returns the number of elements of the tensor.
func (t *Tensor) Elements() int64 {
	n := int64(1)
	for _, d := range t.Shape {
		n *= d
	}
	return n
}

// File is an open safetensors file.
type File struct {
	files    []*os.File
	Tensors  []*Tensor // sorted by part and data offset
	ByName   map[string]*Tensor
	Metadata map[string]string
}

type headerEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

const maxHeaderSize = 256 << 20

// Authors publish large models in parts: model-00001-of-00008.safetensors.
var partName = regexp.MustCompile(`^(.*)-(\d{5})-of-(\d{5})(\.safetensors)$`)

// Part tells which part of how many the file is; 0, 0 for a whole file.
func Part(path string) (n, of int) {
	if m := partName.FindStringSubmatch(filepath.Base(path)); m != nil {
		n, _ = strconv.Atoi(m[2])
		of, _ = strconv.Atoi(m[3])
	}
	return n, of
}

// Parts returns the paths of all parts of the model that path is a part of, or path alone for a whole file.
func Parts(path string) []string {
	m := partName.FindStringSubmatch(filepath.Base(path))
	_, of := Part(path)
	if m == nil || of < 1 || of > 1000 {
		return []string{path}
	}
	out := make([]string, of)
	for i := range out {
		out[i] = filepath.Join(filepath.Dir(path), fmt.Sprintf("%s-%05d-of-%s%s", m[1], i+1, m[3], m[4]))
	}
	return out
}

// Open parses the header of a safetensors file. Any part of a model in parts opens the whole model.
func Open(path string) (*File, error) {
	out := &File{ByName: map[string]*Tensor{}, Metadata: map[string]string{}}
	for _, p := range Parts(path) {
		one, err := openOne(p)
		if err != nil {
			out.Close()
			return nil, err
		}
		out.files = append(out.files, one.files...)
		for _, t := range one.Tensors {
			if out.ByName[t.Name] != nil {
				out.Close()
				return nil, fmt.Errorf("%s: tensor %q is in another part too", p, t.Name)
			}
			out.ByName[t.Name] = t
		}
		out.Tensors = append(out.Tensors, one.Tensors...)
		for k, v := range one.Metadata {
			out.Metadata[k] = v
		}
	}
	return out, nil
}

func openOne(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		f.Close()
		return nil, err
	}
	var lenBuf [8]byte
	if _, err := io.ReadFull(f, lenBuf[:]); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: read header size: %w", path, err)
	}
	hlen := int64(binary.LittleEndian.Uint64(lenBuf[:]))
	if hlen <= 0 || hlen > maxHeaderSize || hlen > st.Size()-8 {
		f.Close()
		return nil, fmt.Errorf("%s: invalid header size %d", path, hlen)
	}
	raw := make([]byte, hlen)
	if _, err := io.ReadFull(f, raw); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: read header: %w", path, err)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(raw, &hdr); err != nil {
		f.Close()
		return nil, fmt.Errorf("%s: parse header: %w", path, err)
	}
	base := 8 + hlen
	out := &File{files: []*os.File{f}, ByName: map[string]*Tensor{}, Metadata: map[string]string{}}
	for name, msg := range hdr {
		if name == "__metadata__" {
			_ = json.Unmarshal(msg, &out.Metadata)
			continue
		}
		var e headerEntry
		if err := json.Unmarshal(msg, &e); err != nil {
			f.Close()
			return nil, fmt.Errorf("%s: tensor %q: %w", path, name, err)
		}
		t := &Tensor{
			Name:   name,
			DType:  e.DType,
			Shape:  e.Shape,
			Offset: base + e.DataOffsets[0],
			Size:   e.DataOffsets[1] - e.DataOffsets[0],
			f:      f,
		}
		if t.Size < 0 || t.Offset+t.Size > st.Size() {
			f.Close()
			return nil, fmt.Errorf("%s: tensor %q is out of file bounds", path, name)
		}
		if es := DTypeSize(t.DType); es > 0 && t.Elements()*es != t.Size {
			f.Close()
			return nil, fmt.Errorf("%s: tensor %q: size %d does not match shape %v (%s)", path, name, t.Size, t.Shape, t.DType)
		}
		out.Tensors = append(out.Tensors, t)
		out.ByName[name] = t
	}
	// An empty tensor has the offset of its neighbour; without a fixed order the same file would convert to different bytes.
	sort.Slice(out.Tensors, func(i, j int) bool {
		a, b := out.Tensors[i], out.Tensors[j]
		if a.Offset != b.Offset {
			return a.Offset < b.Offset
		}
		if a.Size != b.Size {
			return a.Size > b.Size
		}
		return a.Name < b.Name
	})
	return out, nil
}

// Read returns the raw bytes of a tensor.
func (f *File) Read(t *Tensor) ([]byte, error) {
	buf := make([]byte, t.Size)
	if _, err := t.f.ReadAt(buf, t.Offset); err != nil {
		return nil, fmt.Errorf("read tensor %q: %w", t.Name, err)
	}
	return buf, nil
}

// Close closes the underlying files.
func (f *File) Close() error {
	var errs []error
	for _, x := range f.files {
		errs = append(errs, x.Close())
	}
	return errors.Join(errs...)
}

// DTypeSize returns the element size in bytes, or 0 for unknown types.
func DTypeSize(dtype string) int64 {
	switch dtype {
	case "F64", "I64", "U64":
		return 8
	case "F32", "I32", "U32":
		return 4
	case "F16", "BF16", "I16", "U16":
		return 2
	case "F8_E4M3", "F8_E5M2", "I8", "U8", "BOOL":
		return 1
	}
	return 0
}

// OutTensor is one tensor of a file being written.
type OutTensor struct {
	Name  string
	DType string
	Shape []int64
	Size  int64
}

// Writer writes a safetensors file whose header is known in advance.
// Tensors must be written in the order they were planned.
type Writer struct {
	f       *os.File
	w       *bufio.Writer
	plan    []OutTensor
	next    int
	written int64
}

// Create writes the header for the planned tensors and returns a Writer.
func Create(path string, plan []OutTensor, metadata map[string]string) (*Writer, error) {
	hdr := map[string]any{}
	if len(metadata) > 0 {
		hdr["__metadata__"] = metadata
	}
	var off int64
	for _, t := range plan {
		if es := DTypeSize(t.DType); es > 0 {
			n := int64(1)
			for _, d := range t.Shape {
				n *= d
			}
			if n*es != t.Size {
				return nil, fmt.Errorf("planned tensor %q: size %d does not match shape %v (%s)", t.Name, t.Size, t.Shape, t.DType)
			}
		}
		shape := t.Shape
		if shape == nil {
			shape = []int64{}
		}
		hdr[t.Name] = headerEntry{DType: t.DType, Shape: shape, DataOffsets: [2]int64{off, off + t.Size}}
		off += t.Size
	}
	raw, err := json.Marshal(hdr)
	if err != nil {
		return nil, err
	}
	// Pad the header with spaces so tensor data starts 8-byte aligned.
	for (len(raw))%8 != 0 {
		raw = append(raw, ' ')
	}
	f, err := os.Create(path)
	if err != nil {
		return nil, err
	}
	w := bufio.NewWriterSize(f, 4<<20)
	var lenBuf [8]byte
	binary.LittleEndian.PutUint64(lenBuf[:], uint64(len(raw)))
	if _, err := w.Write(lenBuf[:]); err != nil {
		f.Close()
		return nil, err
	}
	if _, err := w.Write(raw); err != nil {
		f.Close()
		return nil, err
	}
	return &Writer{f: f, w: w, plan: plan}, nil
}

// Write writes the data of the next planned tensor.
func (w *Writer) Write(name string, data []byte) error {
	if w.next >= len(w.plan) {
		return fmt.Errorf("unexpected tensor %q: all planned tensors are written", name)
	}
	p := w.plan[w.next]
	if p.Name != name || int64(len(data)) != p.Size {
		return fmt.Errorf("tensor order/size mismatch: got %q (%d bytes), planned %q (%d bytes)", name, len(data), p.Name, p.Size)
	}
	if _, err := w.w.Write(data); err != nil {
		return err
	}
	w.next++
	w.written += int64(len(data))
	return nil
}

// Close flushes the file and checks that every planned tensor was written.
func (w *Writer) Close() error {
	if err := w.w.Flush(); err != nil {
		w.f.Close()
		return err
	}
	if err := w.f.Close(); err != nil {
		return err
	}
	if w.next != len(w.plan) {
		return fmt.Errorf("only %d of %d planned tensors were written", w.next, len(w.plan))
	}
	return nil
}
