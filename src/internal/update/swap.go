package update

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"frugalsdcpp/internal/version"
)

// journal is written before the first file moves, so a swap the power cut short is undone at the next start.
type journal struct {
	To    string `json:"to"`
	Units []unit `json:"units"`
}

// unit is a file or a whole folder that is replaced at once.
type unit struct {
	New string `json:"new"` // its path in the archive
	Old string `json:"old"` // its path in the program folder
	Had bool   `json:"had"` // there was one before
}

// units lists what of the new version goes into home. A folder of the program is replaced as a whole, so files a new
// version no longer has do not stay. What belongs to the person is left alone: models (only missing files are added),
// outputs, logs, config.json and everything the archive does not have.
func units(home, exe, fresh string) ([]unit, error) {
	var out []unit
	add := func(name, old string) {
		out = append(out, unit{New: name, Old: old, Had: exists(filepath.Join(home, old))})
	}
	top, err := os.ReadDir(fresh)
	if err != nil {
		return nil, err
	}
	for _, e := range top {
		switch name := e.Name(); name {
		case "outputs", "logs", programName():
		case "config.json":
			if !exists(filepath.Join(home, name)) {
				add(name, name)
			}
		case "sdcpp":
			builds, err := os.ReadDir(filepath.Join(fresh, name))
			if err != nil {
				return nil, err
			}
			for _, b := range builds {
				add(filepath.Join(name, b.Name()), filepath.Join(name, b.Name()))
			}
		case "models":
			err := filepath.WalkDir(filepath.Join(fresh, name), func(p string, d os.DirEntry, err error) error {
				if err != nil || d.IsDir() {
					return err
				}
				rel, err := filepath.Rel(fresh, p)
				if err == nil && (rel == filepath.Join("models", "README.md") || !exists(filepath.Join(home, rel))) {
					add(rel, rel)
				}
				return err
			})
			if err != nil {
				return nil, err
			}
		default:
			add(name, name)
		}
	}
	if !exists(filepath.Join(fresh, programName())) {
		return nil, errors.New("the archive has no program")
	}
	add(programName(), exe) // the last: with it the new version is complete
	return out, nil
}

// swap moves the files of fresh into home and the old ones into previous/. On an error everything goes back.
func swap(home, exe, fresh, to string, wait time.Duration) error {
	list, err := units(home, exe, fresh)
	if err != nil {
		return err
	}
	prev, trash := filepath.Join(home, previousDir), filepath.Join(home, workDir, "trash")
	_ = os.RemoveAll(trash)
	if exists(prev) && !ours(prev, exe) { // a folder of the person that has the same name is kept
		if err := os.Rename(prev, fmt.Sprintf("%s-%d", prev, time.Now().UnixNano())); err != nil {
			return err
		}
	}
	if exists(prev) { // moved first: a program that still runs from it can be moved, but not deleted
		if err := os.Rename(prev, trash); err != nil {
			return err
		}
	}
	if err := os.MkdirAll(prev, 0o755); err != nil {
		return err
	}
	data, err := json.Marshal(journal{To: to, Units: list})
	if err != nil {
		return err
	}
	log := filepath.Join(home, workDir, journalFile)
	if err := writeSynced(log, data); err != nil {
		return err
	}
	for _, u := range list {
		final, old := filepath.Join(home, u.Old), filepath.Join(prev, u.Old)
		err := os.MkdirAll(filepath.Dir(old), 0o755)
		if err == nil {
			err = os.MkdirAll(filepath.Dir(final), 0o755)
		}
		if err == nil && u.Had {
			err = move(final, old, wait)
		}
		if err == nil {
			err = move(filepath.Join(fresh, u.New), final, wait)
		}
		if err != nil {
			return errors.Join(fmt.Errorf("%s: %w", u.Old, err), undo(home, list, wait), os.Remove(log))
		}
	}
	if err := os.Remove(log); err != nil {
		return err
	}
	_ = os.RemoveAll(filepath.Join(home, workDir)) // what stays is removed at the next start
	return nil
}

// ours: the folder previous/ was made by an update. It then has the program that was replaced, or, after a swap that was
// undone, no files at all.
func ours(prev, exe string) bool {
	if exists(filepath.Join(prev, exe)) {
		return true
	}
	return filepath.WalkDir(prev, func(_ string, d os.DirEntry, err error) error {
		if err == nil && !d.IsDir() {
			err = os.ErrExist
		}
		return err
	}) == nil
}

// undo puts back what is in previous/ and removes what had nothing before it.
func undo(home string, list []unit, wait time.Duration) error {
	var errs []error
	for i := len(list) - 1; i >= 0; i-- {
		u := list[i]
		final, old := filepath.Join(home, u.Old), filepath.Join(home, previousDir, u.Old)
		moved := exists(old)
		if !moved && (u.Had || exists(filepath.Join(home, workDir, "new", u.New))) {
			continue // it was not reached
		}
		if exists(final) {
			// Aside, not deleted: it may be the file of a running program.
			aside := filepath.Join(home, workDir, fmt.Sprintf("undone-%d-%d", time.Now().UnixNano(), i))
			if err := move(final, aside, wait); err != nil {
				errs = append(errs, err)
				continue
			}
			_ = os.RemoveAll(aside)
		}
		if moved {
			errs = append(errs, move(old, final, wait))
		}
	}
	return errors.Join(errs...)
}

// move renames, trying again for wait: an antivirus or a program that has just stopped may hold a file for a moment.
func move(from, to string, wait time.Duration) error {
	for end := time.Now().Add(wait); ; time.Sleep(200 * time.Millisecond) {
		err := os.Rename(from, to)
		if err == nil || os.IsNotExist(err) || time.Now().After(end) {
			return err
		}
	}
}

// Recover finishes what a power cut left; call it at the start, before the engine runs. home is the program's folder.
func Recover(home string) error {
	work := filepath.Join(home, workDir)
	if !exists(work) {
		return nil
	}
	log := filepath.Join(work, journalFile)
	if data, err := os.ReadFile(log); err == nil {
		var j journal
		if err := json.Unmarshal(data, &j); err != nil {
			return os.Remove(log) // cut while it was written: nothing was moved yet
		}
		if j.To != version.Version { // the program is the last to change, so the swap was not finished
			if err := undo(home, j.Units, 2*time.Second); err != nil {
				return err
			}
		}
		if err := os.Remove(log); err != nil {
			return err
		}
	}
	_ = os.RemoveAll(filepath.Join(work, "new"))
	_ = os.RemoveAll(filepath.Join(work, "trash"))
	if left, _ := filepath.Glob(filepath.Join(work, "undone-*")); left != nil {
		for _, p := range left {
			_ = os.RemoveAll(p)
		}
	}
	_ = os.Remove(work) // only if empty: a finished download stays
	return nil
}

func writeSynced(path string, data []byte) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	_, err = f.Write(data)
	return errors.Join(err, f.Sync(), f.Close())
}
