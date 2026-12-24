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
