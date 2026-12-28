package hardware

import (
	"context"
	"encoding/binary"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"syscall"
	"time"
	"unsafe"
)

func cpuName() string {
	var key syscall.Handle
	path, _ := syscall.UTF16PtrFromString(`HARDWARE\DESCRIPTION\System\CentralProcessor\0`)
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, path, 0, syscall.KEY_READ, &key) != nil {
		return ""
	}
	defer syscall.RegCloseKey(key)
	name, _ := syscall.UTF16PtrFromString("ProcessorNameString")
	buf := make([]uint16, 256)
	n := uint32(len(buf) * 2)
	if syscall.RegQueryValueEx(key, name, nil, nil, (*byte)(unsafe.Pointer(&buf[0])), &n) != nil {
		return ""
	}
	return syscall.UTF16ToString(buf)
}

// memoryStatusEx is MEMORYSTATUSEX from the Windows API.
type memoryStatusEx struct {
	Length               uint32
	MemoryLoad           uint32
	TotalPhys            uint64
	AvailPhys            uint64
	TotalPageFile        uint64
	AvailPageFile        uint64
	TotalVirtual         uint64
	AvailVirtual         uint64
	AvailExtendedVirtual uint64
}

func memory() memoryStatusEx {
	m := memoryStatusEx{}
	m.Length = uint32(unsafe.Sizeof(m))
	proc := syscall.NewLazyDLL("kernel32.dll").NewProc("GlobalMemoryStatusEx")
	if r, _, _ := proc.Call(uintptr(unsafe.Pointer(&m))); r == 0 {
		return memoryStatusEx{}
	}
	return m
}

func ramBytes() uint64 { return memory().TotalPhys }
func freeRAM() uint64  { return memory().AvailPhys }

func freeDisk(dir string) uint64 {
	p, err := syscall.UTF16PtrFromString(dir)
	if err != nil || dir == "" {
		return 0
	}
	var free uint64
	proc := syscall.NewLazyDLL("kernel32.dll").NewProc("GetDiskFreeSpaceExW")
	if r, _, _ := proc.Call(uintptr(unsafe.Pointer(p)), uintptr(unsafe.Pointer(&free)), 0, 0); r == 0 {
		return 0
	}
	return free
}

// onBattery reads SYSTEM_POWER_STATUS: ACLineStatus 0 is "on battery" (1: mains, 255: unknown).
func onBattery() bool {
	st := [12]byte{255}
	proc := syscall.NewLazyDLL("kernel32.dll").NewProc("GetSystemPowerStatus")
	r, _, _ := proc.Call(uintptr(unsafe.Pointer(&st[0])))
	return r != 0 && st[0] == 0
}

// displayClass is the registry key of the "Display adapters" device class; each card is a numbered subkey
// with DriverDesc (its name), ProviderName (the driver maker) and HardwareInformation.qwMemorySize (VRAM).
const displayClass = `SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}`

func gpus() []GPU {
	var class syscall.Handle
	p, _ := syscall.UTF16PtrFromString(displayClass)
	if syscall.RegOpenKeyEx(syscall.HKEY_LOCAL_MACHINE, p, 0, syscall.KEY_READ, &class) != nil {
		return nil
	}
	defer syscall.RegCloseKey(class)
	var out []GPU
	for i := uint32(0); i < 64; i++ {
		buf := make([]uint16, 256)
		n := uint32(len(buf))
		if syscall.RegEnumKeyEx(class, i, &buf[0], &n, nil, nil, nil, nil) != nil {
			break
		}
		sub := syscall.UTF16ToString(buf[:n])
		if len(sub) != 4 { // "0000", "0001", ...; "Properties" and the like are not cards
			continue
		}
		var key syscall.Handle
		sp, _ := syscall.UTF16PtrFromString(sub)
		if syscall.RegOpenKeyEx(class, sp, 0, syscall.KEY_READ, &key) != nil {
			continue
		}
		name := regString(key, "DriverDesc")
		provider := regString(key, "ProviderName")
		mem := regUint(key, "HardwareInformation.qwMemorySize")
		if mem == 0 {
			mem = regUint(key, "HardwareInformation.MemorySize")
		}
		syscall.RegCloseKey(key)
		if name == "" || strings.Contains(name, "Microsoft Basic") || strings.Contains(name, "Remote Display") {
			continue
		}
		out = append(out, GPU{Name: tidyGPU(name), Vendor: vendorOf(name, provider), VRAMMB: int(mem >> 20)})
	}
	for _, g := range out {
		if g.Vendor == "nvidia" {
			addCompute(out, askSMI("name,compute_cap,driver_version"))
			break
		}
	}
	return out
}

// askSMI asks NVIDIA's own tool, which comes with the driver, for some fields of each card; "" without it.
func askSMI(fields string) string {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	cmd := exec.CommandContext(ctx, filepath.Join(os.Getenv("SystemRoot"), "System32", "nvidia-smi.exe"),
		"--query-gpu="+fields, "--format=csv,noheader,nounits")
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true}
	b, err := cmd.Output()
	if err != nil {
		return ""
	}
	return string(b)
}

func tidyGPU(s string) string {
	for _, junk := range []string{"(R)", "(TM)", "(tm)"} {
		s = strings.ReplaceAll(s, junk, "")
	}
	return strings.Join(strings.Fields(s), " ")
}

func regValue(key syscall.Handle, name string) ([]byte, uint32) {
	np, _ := syscall.UTF16PtrFromString(name)
	var typ, n uint32
	if syscall.RegQueryValueEx(key, np, nil, &typ, nil, &n) != nil || n == 0 {
		return nil, 0
	}
	buf := make([]byte, n)
	if syscall.RegQueryValueEx(key, np, nil, &typ, &buf[0], &n) != nil {
		return nil, 0
	}
	return buf[:n], typ
}

func regString(key syscall.Handle, name string) string {
	b, typ := regValue(key, name)
	if typ != syscall.REG_SZ || len(b) < 2 {
		return ""
	}
	u := make([]uint16, len(b)/2)
	for i := range u {
		u[i] = binary.LittleEndian.Uint16(b[2*i:])
	}
	return syscall.UTF16ToString(u)
}

// regUint reads a REG_DWORD, REG_QWORD or a 4/8-byte REG_BINARY (older drivers store the memory size so).
func regUint(key syscall.Handle, name string) uint64 {
	b, _ := regValue(key, name)
	switch len(b) {
	case 4:
		return uint64(binary.LittleEndian.Uint32(b))
	case 8:
		return binary.LittleEndian.Uint64(b)
	}
	return 0
}
