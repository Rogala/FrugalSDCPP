package engine

import (
	"os/exec"
	"sync"
	"syscall"
	"unsafe"
)

// On Windows a child process outlives its parent. sd-server holds several GB of RAM, so it is put into a job
// object that the system closes, killing the child, when FrugalSDCPP exits for any reason (even a crash).

var (
	kernel32                     = syscall.NewLazyDLL("kernel32.dll")
	procCreateJobObjectW         = kernel32.NewProc("CreateJobObjectW")
	procSetInformationJobObject  = kernel32.NewProc("SetInformationJobObject")
	procAssignProcessToJobObject = kernel32.NewProc("AssignProcessToJobObject")
	procOpenProcess              = kernel32.NewProc("OpenProcess")

	jobOnce   sync.Once
	jobHandle uintptr
)

const (
	jobObjectExtendedLimitInformation = 9
	jobObjectLimitKillOnJobClose      = 0x2000
	processSetQuota                   = 0x0100
	processTerminate                  = 0x0001
)

type ioCounters struct{ ReadOps, WriteOps, OtherOps, ReadBytes, WriteBytes, OtherBytes uint64 }

type basicLimitInformation struct {
	PerProcessUserTimeLimit int64
	PerJobUserTimeLimit     int64
	LimitFlags              uint32
	MinimumWorkingSetSize   uintptr
	MaximumWorkingSetSize   uintptr
	ActiveProcessLimit      uint32
	Affinity                uintptr
	PriorityClass           uint32
	SchedulingClass         uint32
}

type extendedLimitInformation struct {
	Basic                 basicLimitInformation
	IO                    ioCounters
	ProcessMemoryLimit    uintptr
	JobMemoryLimit        uintptr
	PeakProcessMemoryUsed uintptr
	PeakJobMemoryUsed     uintptr
}

func killOnCloseJob() uintptr {
	jobOnce.Do(func() {
		h, _, _ := procCreateJobObjectW.Call(0, 0)
		if h == 0 {
			return
		}
		var info extendedLimitInformation
		info.Basic.LimitFlags = jobObjectLimitKillOnJobClose
		ok, _, _ := procSetInformationJobObject.Call(h, jobObjectExtendedLimitInformation,
			uintptr(unsafe.Pointer(&info)), unsafe.Sizeof(info))
		if ok != 0 {
			jobHandle = h // kept open for FrugalSDCPP's whole life on purpose
		}
	})
	return jobHandle
}

func prepareChild(cmd *exec.Cmd) {}

// bindChild puts the started child into the kill-on-close job. If that fails the child still runs,
// it just may survive a crash of FrugalSDCPP.
func bindChild(cmd *exec.Cmd) {
	job := killOnCloseJob()
	if job == 0 || cmd.Process == nil {
		return
	}
	h, _, _ := procOpenProcess.Call(processSetQuota|processTerminate, 0, uintptr(cmd.Process.Pid))
	if h == 0 {
		return
	}
	defer syscall.CloseHandle(syscall.Handle(h))
	procAssignProcessToJobObject.Call(job, h)
}
