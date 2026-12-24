package quant

import "syscall"

func drives() []Folder {
	mask, _, _ := syscall.NewLazyDLL("kernel32.dll").NewProc("GetLogicalDrives").Call()
	var out []Folder
	for i := 0; i < 26; i++ {
		if mask&(1<<i) != 0 {
			d := string(rune('A'+i)) + `:\`
			out = append(out, Folder{Name: d, Path: d})
		}
	}
	return out
}
