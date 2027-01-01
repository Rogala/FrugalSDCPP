package hardware

import (
	"os"
	"path/filepath"
	"testing"
)

func TestTidy(t *testing.T) {
	for in, want := range map[string]string{
		"12th Gen Intel(R) Core(TM) i3-12100":     "Intel Core i3-12100",
		"Intel(R) Core(TM) i5-4590 CPU @ 3.30GHz": "Intel Core i5-4590",
		"AMD Ryzen 5 5600G with Radeon Graphics":  "AMD Ryzen 5 5600G with Radeon Graphics",
		"AMD Ryzen 7 3700X 8-Core Processor":      "AMD Ryzen 7 3700X 8-Core",
	} {
		if got := tidy(in); got != want {
			t.Errorf("tidy(%q) = %q, want %q", in, got, want)
		}
	}
}

func TestDetect(t *testing.T) {
	i := Detect()
	t.Logf("%+v", i)
	if i.Threads < 1 || i.RAMGB <= 0 {
		t.Errorf("Detect() = %+v", i)
	}
}

func TestAddCompute(t *testing.T) {
	list := []GPU{{Name: "NVIDIA GeForce RTX 3050", Vendor: "nvidia"}, {Name: "NVIDIA GeForce RTX 5050", Vendor: "nvidia"}, {Name: "UHD", Vendor: "intel"}}
	addCompute(list, "NVIDIA GeForce RTX 3050, 8.6, 516.94\r\nNVIDIA GeForce RTX 5050, 12.0, 581.80\r\nbroken\r\n")
	if list[0].Compute != 8.6 || list[1].Compute != 12 || list[2].Compute != 0 {
		t.Fatalf("%+v", list)
	}
	if !list[0].OldDriver() || list[1].OldDriver() || list[2].OldDriver() {
		t.Fatalf("drivers: %+v", list)
	}
}

func TestNow(t *testing.T) {
	l := Now(".")
	t.Logf("%+v", l)
	if total := Detect().RAMGB; l.FreeRAMGB <= 0 || l.FreeRAMGB > total || l.FreeDiskGB <= 0 {
		t.Errorf("Now() = %+v of %.1f GB RAM", l, total)
	}
	if Now("").FreeDiskGB != 0 {
		t.Error("no folder: want 0")
	}
}

func TestBestGPU(t *testing.T) {
	i := Info{GPUs: []GPU{{Name: "Intel UHD 730", Vendor: "intel"}, {Name: "GT 1030", Vendor: "nvidia", VRAMMB: 2048},
		{Name: "RX 580", Vendor: "amd", VRAMMB: 8192}}}
	if g := i.BestGPU(); g == nil || g.Name != "GT 1030" {
		t.Fatalf("best = %+v, want the NVIDIA card", g)
	}
	if g := (Info{GPUs: []GPU{{Vendor: "intel"}}}).BestGPU(); g != nil {
		t.Fatalf("an Intel chip was picked: %+v", g)
	}
	for name, small := range map[string]bool{"AMD Radeon(TM) Graphics": true, "AMD Radeon(TM) Vega 8 Graphics": true, "AMD Radeon(TM) RX Vega 10 Graphics": true,
		"AMD Radeon 780M Graphics": false, "AMD Radeon(TM) 680M": false, "AMD Radeon RX 6600": false, "Radeon RX Vega 56": false, "AMD Radeon": false} {
		if g := (GPU{Name: name, Vendor: "amd"}); g.Small() != small {
			t.Errorf("%s: small = %v", name, !small)
		}
	}
	if !(GPU{Name: "AMD Radeon", Vendor: "amd", VRAMMB: 512}).Small() || (GPU{Name: "AMD Radeon", Vendor: "amd", VRAMMB: 8192}).Small() {
		t.Error("Linux: 512 MB is the graphics inside the processor, 8 GB is a card")
	}
	laptop := Info{GPUs: []GPU{{Name: "AMD Radeon(TM) Graphics", Vendor: "amd", VRAMMB: 4096}, {Name: "AMD Radeon RX 6500M", Vendor: "amd", VRAMMB: 4096}}}
	if g := laptop.BestGPU(); g.Name != "AMD Radeon RX 6500M" {
		t.Errorf("best = %+v, want the card", g)
	}
	if v := vendorOf("Radeon RX 6600", "Advanced Micro Devices, Inc."); v != "amd" {
		t.Fatal(v)
	}
	t.Logf("this PC: %+v", Detect().GPUs)
}

func TestParseSMI(t *testing.T) {
	got := parseSMI("NVIDIA GeForce GT 1030, 2048, 6.1, 550.163.01\n")
	want := GPU{Name: "NVIDIA GeForce GT 1030", Vendor: "nvidia", VRAMMB: 2048, Compute: 6.1, Driver: "550.163.01"}
	if len(got) != 1 || got[0] != want {
		t.Errorf("got %+v, want %+v", got, want)
	}
	if got := parseSMI("NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.\n"); got != nil {
		t.Errorf("an error message read as a card: %+v", got)
	}
}

func TestDRMCards(t *testing.T) {
	dir := t.TempDir()
	put := func(name, text string) {
		p := filepath.Join(dir, filepath.FromSlash(name))
		os.MkdirAll(filepath.Dir(p), 0o755)
		os.WriteFile(p, []byte(text+"\n"), 0o644)
	}
	put("card0/device/vendor", "0x8086")
	put("card1/device/vendor", "0x1002")
	put("card1/device/mem_info_vram_total", "8573157376")
	put("card1-HDMI-A-1/device/vendor", "0x1002") // a connector of card1
	put("card2/device/vendor", "0x10de")          // nouveau: nvidia-smi lists the usable ones
	put("card3/device/vendor", "0x15ad")          // a virtual machine's screen
	got := drmCards(dir)
	if len(got) != 2 || got[0].Vendor != "intel" || got[1].Vendor != "amd" || got[1].VRAMMB != 8176 {
		t.Errorf("got %+v", got)
	}
}

// With an RTX 5060 for the work and a GT 1030 for the screen sd-server is shown only the first, whatever their order.
func TestMainCard(t *testing.T) {
	for csv, want := range map[string]string{
		"GPU-aa, 2048\nGPU-bb, 8151\n": "GPU-bb", "GPU-bb, 8151\r\nGPU-aa, 2048\r\n": "GPU-bb", "GPU-aa, 2048\n": "", "": "", "No devices were found": ""} {
		if got := mainCard(csv); got != want {
			t.Errorf("%q: %q, want %q", csv, got, want)
		}
	}
}

func TestAttentions(t *testing.T) {
	for _, c := range []struct {
		g     GPU
		build string
		want  int
	}{{GPU{Vendor: "nvidia", Compute: 6.1}, "cuda12", 0}, {GPU{Vendor: "nvidia"}, "cuda12", 0}, {GPU{Vendor: "nvidia", Compute: 7.5}, "cuda12", 1},
		{GPU{Vendor: "nvidia", Compute: 8.6}, "cuda12", 3}, {GPU{Vendor: "nvidia", Compute: 8.9}, "cuda12", 4}, {GPU{Vendor: "nvidia", Compute: 12}, "cuda12", 4},
		{GPU{Vendor: "nvidia", Compute: 12}, "cpu", 0}, {GPU{Vendor: "nvidia", Compute: 6.1}, "vulkan", 0}, {GPU{Vendor: "nvidia", Compute: 12}, "vulkan", 2},
		{GPU{Vendor: "amd", Name: "AMD Radeon RX 9070"}, "vulkan", 2}, {GPU{Vendor: "amd", Name: "AMD Radeon(TM) Graphics"}, "vulkan", 0},
		{GPU{Vendor: "intel", Name: "Intel(R) Arc(TM) B570 Graphics"}, "vulkan", 2}, {GPU{Vendor: "intel", Name: "Intel(R) UHD Graphics 730"}, "vulkan", 0}} {
		if got := (Info{GPUs: []GPU{c.g}}).Attentions(c.build); len(got) != c.want {
			t.Errorf("%+v on %s: %v", c.g, c.build, got)
		}
	}
}

func TestInContainer(t *testing.T) {
	const gb = 1 << 30
	for _, c := range []struct {
		name, max, current, stat string
		total, free              uint64
	}{
		{"no files: not a container", "", "", "", 64 * gb, 50 * gb},
		{"no limit", "max\n", "1073741824\n", "", 64 * gb, 50 * gb},
		{"limit above the PC", "137438953472\n", "1073741824\n", "", 64 * gb, 50 * gb},
		{"24 GB, 10 used, 4 of them files", "25769803776\n", "10737418240\n", "anon 6442450944\ninactive_file 3221225472\nactive_file 1073741824\n", 24 * gb, 18 * gb},
		{"the PC itself is nearly full", "64424509440\n", "0\n", "", 60 * gb, 50 * gb},
		{"over the limit", "1073741824\n", "2147483648\n", "", gb, 0},
	} {
		dir := t.TempDir()
		for name, text := range map[string]string{"memory.max": c.max, "memory.current": c.current, "memory.stat": c.stat} {
			if text != "" {
				if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o644); err != nil {
					t.Fatal(err)
				}
			}
		}
		if total, free := inContainer(dir, 64*gb, 50*gb); total != c.total || free != c.free {
			t.Errorf("%s: %d, %d, want %d, %d", c.name, total, free, c.total, c.free)
		}
	}
}
