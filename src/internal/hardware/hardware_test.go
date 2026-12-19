package hardware

import "testing"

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
