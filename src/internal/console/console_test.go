package console

import (
	"fmt"
	"slices"
	"strings"
	"testing"
)

// Lines of a real log of sd-server (master-1282).
func TestReader(t *testing.T) {
	const log = "[I] loading 138/244 tensors from D:\\ae.safetensors --- model_loader.cpp:1256\n" +
		"\r  |######       | 574/1084 -   2.50GB/s\x1b[K\r\n" +
		"[W] host memory precheck estimated 328228864 bytes --- residency_capacity.cpp:256\n" +
		"[I] encode_prompt completed in 1.92 s --- executor.cpp:22\n" +
		"[I] sampling started: method=euler, steps=8 --- sampling.cpp:59\n" +
		"\r  |################| 654/654 -   1.98GB/s\x1b[K\r\n" +
		"\r  |============>   | 2/8 -  25.78s/it - ETA 02:35\x1b[K" +
		"\r  |================| 8/8 -  25.30s/it\x1b[K\r\n" +
		"[I] sample completed in 208.19 s --- executor.cpp:22\n" +
		"[I] vae_decode completed in 840.00 ms --- executor.cpp:22\n" +
		"[I] DGL execution completed in 234.01 s --- executor.cpp:22\n" +
		"[E] not enough memory --- ggml.cpp:1\n"
	want := []string{
		"  [###############---------------] 574/1084  2.50GB/s  loading the model",
		"  [------------------------------] 0/8  first step",
		"  [#######-----------------------] 2/8  25.78s/it  02:35 left",
		"  [##############################] 8/8  25.30s/it",
		"  done in 234.0 s: text 1.9 s, steps 208.2 s (25.30s/it), VAE 0.8 s, the rest 23.1 s",
	}
	for _, size := range []int{1, 7, len(log)} { // the log is read in any pieces
		var got []string
		r := reader{out: func(m message) { got = append(got, m.text) }}
		for i := 0; i < len(log); i += size {
			r.add([]byte(log[i:min(i+size, len(log))]))
		}
		if !slices.Equal(got, want) {
			t.Errorf("pieces of %d: %q, want %q", size, got, want)
		}
	}
}

// A buffer that did not fit: the engine went on in smaller parts, so its errors are not shown (RTX 5060, 15 s of 1280x704).
func TestErrors(t *testing.T) {
	for _, c := range []struct {
		log  string
		want []string
	}{
		{"[E] out of memory --- a\n[I] x retrying device allocation with 512 tokens per tile --- b\n\r  |=| 1/3 -  69.70s/it - ETA 02:19\x1b[K\r",
			[]string{"  failed: why"}},
		{"[E] out of memory --- a\n", []string{"  error: out of memory", "  failed: why"}},
	} {
		out := make(chan message, 9)
		old := queue
		queue = out
		r := reader{out: func(message) {}}
		r.add([]byte(c.log))
		Failed(c.log, "why")
		Failed(c.log, "why")
		queue = old
		close(out)
		var got []string
		for m := range out {
			got = append(got, m.text)
		}
		if !slices.Equal(got, c.want) {
			t.Errorf("%q, want %q", got, c.want)
		}
	}
}

// A video made in two passes: LTX-2.3 with its upscaler.
func TestTwoPasses(t *testing.T) {
	const pass = "[I] sampling started: method=euler, steps=2 --- x\n\r  |==| 2/2 -   %s\x1b[K\r\n[I] sample completed in %s s --- x\n"
	last := ""
	r := reader{out: func(m message) { last = m.text }}
	r.add([]byte(fmt.Sprintf(pass, "2.04it/s", "1.00") + fmt.Sprintf(pass, "1.11s/it", "2.20") + "[I] DGL execution completed in 3.50 s --- x\n"))
	if want := "  done in 3.5 s: steps 3.2 s (2.04it/s, then 1.11s/it)"; last != want {
		t.Errorf("%q, want %q", last, want)
	}
}

func TestShow(t *testing.T) {
	in := func() chan message {
		c := make(chan message, 3)
		c <- message{text: "long bar", bar: true}
		c <- message{text: "bar", bar: true}
		c <- message{text: "end"}
		close(c)
		return c
	}
	var window, file strings.Builder
	show(&window, in(), true)
	show(&file, in(), false)
	if w := "\rlong bar\rbar     \r   \rend\n"; window.String() != w {
		t.Errorf("window %q, want %q", window.String(), w)
	}
	if file.String() != "end\n" {
		t.Errorf("file %q", file.String())
	}
}
