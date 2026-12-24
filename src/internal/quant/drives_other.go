//go:build !windows

package quant

import "os"

// The usual places of files and of other disks on Linux.
func drives() []Folder {
	out := []Folder{{Name: "/", Path: "/"}}
	home, _ := os.UserHomeDir()
	for _, d := range []string{home, "/mnt", "/media", "/run/media"} {
		if info, err := os.Stat(d); d != "" && d != "/" && err == nil && info.IsDir() {
			out = append(out, Folder{Name: d, Path: d})
		}
	}
	return out
}
