// Package safetensors reads and writes safetensors files one tensor at a time,
// so that models larger than RAM can be converted.
package safetensors

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"sort"
)

// Tensor describes one tensor entry of a safetensors header.
type Tensor struct {
	Name   string
	DType  string
	Shape  []int64
	Offset int64 // absolute offset of the data in the file
	Size   int64 // data size in bytes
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
	f        *os.File
	Tensors  []*Tensor // sorted by data offset
	ByName   map[string]*Tensor
	Metadata map[string]string
}

type headerEntry struct {
	DType       string   `json:"dtype"`
	Shape       []int64  `json:"shape"`
	DataOffsets [2]int64 `json:"data_offsets"`
}

const maxHeaderSize = 256 << 20

// Open parses the header of a safetensors file.
func Open(path string) (*File, error) {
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
	out := &File{f: f, ByName: map[string]*Tensor{}, Metadata: map[string]string{}}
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
	sort.Slice(out.Tensors, func(i, j int) bool { return out.Tensors[i].Offset < out.Tensors[j].Offset })
	return out, nil
}

// Read returns the raw bytes of a tensor.
func (f *File) Read(t *Tensor) ([]byte, error) {
	buf := make([]byte, t.Size)
	if _, err := f.f.ReadAt(buf, t.Offset); err != nil {
		return nil, fmt.Errorf("read tensor %q: %w", t.Name, err)
	}
	return buf, nil
}

// Close closes the underlying file.
func (f *File) Close() error { return f.f.Close() }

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
