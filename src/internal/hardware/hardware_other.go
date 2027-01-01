//go:build !windows

package hardware

import (
	"bufio"
	"context"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"time"
)

// cpuName reads "model name" from /proc/cpuinfo (Linux); elsewhere it stays empty.
func cpuName() string {
	f, err := os.Open("/proc/cpuinfo")
	if err != nil {
		return ""
	}
	defer f.Close()
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		if k, v, ok := strings.Cut(sc.Text(), ":"); ok && strings.TrimSpace(k) == "model name" {
			return strings.TrimSpace(v)
		}
	}
	return ""
}

// ramBytes and freeRAM read /proc/meminfo (Linux); elsewhere they are 0. In a container /proc/meminfo shows the whole PC,
// so the container's own limit counts too: Docker ends a program that goes over it.
func ramBytes() uint64 {
	total, _ := inContainer(cgroupDir, meminfo("MemTotal:"), 0)
	return total
}

func freeRAM() uint64 {
	_, free := inContainer(cgroupDir, meminfo("MemTotal:"), meminfo("MemAvailable:"))
	return free
}

const cgroupDir = "/sys/fs/cgroup" // in a container this is the container's own group

func freeDisk(dir string) uint64 {
	var st syscall.Statfs_t
	if dir == "" || syscall.Statfs(dir, &st) != nil {
		return 0
	}
	return uint64(st.Bavail) * uint64(st.Bsize)
}

// onBattery: Linux lists the charger as a power supply of type Mains.
func onBattery() bool {
	types, _ := filepath.Glob("/sys/class/power_supply/*/type")
	for _, p := range types {
		if b, _ := os.ReadFile(p); strings.TrimSpace(string(b)) == "Mains" {
			on, err := os.ReadFile(filepath.Join(filepath.Dir(p), "online"))
			return err == nil && strings.TrimSpace(string(on)) == "0"
		}
	}
	return false
}

func meminfo(field string) uint64 {
	b, err := os.ReadFile("/proc/meminfo")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) >= 2 && f[0] == field {
			kb, _ := strconv.ParseUint(f[1], 10, 64)
			return kb * 1024
		}
	}
	return 0
}

// gpus lists the cards of Linux (/sys/class/drm). NVIDIA cards come from nvidia-smi, which is installed with
// NVIDIA's driver: without that driver (nouveau) a card is not listed, and the processor does the work.
func gpus() []GPU {
	out := parseSMI(askSMI("name,memory.total,compute_cap,driver_version"))
	return append(out, drmCards("/sys/class/drm")...)
}

// askSMI asks nvidia-smi for some fields of each card; "" without it.
func askSMI(fields string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	b, err := exec.CommandContext(ctx, "nvidia-smi", "--query-gpu="+fields,
		"--format=csv,noheader,nounits").Output()
	if err != nil {
		return ""
	}
	return string(b)
}
