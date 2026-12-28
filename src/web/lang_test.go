package web

import (
	"encoding/json"
	"io/fs"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// These checks guard translation pull requests: every language file must be valid, listed in lang/index.json and
// use only keys that exist in lang/en.json; en.json must hold every text the UI passes to t().

type langEntry struct {
	Code string `json:"code"`
	Name string `json:"name"`
}

func readLang(t *testing.T, name string) map[string]string {
	t.Helper()
	b, err := fs.ReadFile(Files, "lang/"+name)
	if err != nil {
		t.Fatal(err)
	}
	var m map[string]string
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("lang/%s: %v (values must all be strings)", name, err)
	}
	return m
}

func TestLanguages(t *testing.T) {
	b, err := fs.ReadFile(Files, "lang/index.json")
	if err != nil {
		t.Fatal(err)
	}
	var list []langEntry
	if err := json.Unmarshal(b, &list); err != nil {
		t.Fatalf("lang/index.json: %v", err)
	}
	listed := map[string]bool{}
	for _, l := range list {
		if l.Code == "" || l.Name == "" || listed[l.Code] {
			t.Errorf("lang/index.json: bad or repeated entry %+v", l)
		}
		listed[l.Code] = true
	}

	en := readLang(t, "en.json")
	for k, v := range en {
		if !strings.HasPrefix(k, "_") && k != v {
			t.Errorf("lang/en.json: value of %q must equal its key", k)
		}
	}

	files, _ := fs.Glob(Files, "lang/*.json")
	for _, f := range files {
		name := strings.TrimPrefix(f, "lang/")
		if name == "index.json" {
			continue
		}
		code := strings.TrimSuffix(name, ".json")
		if !listed[code] {
			t.Errorf("lang/%s is not listed in lang/index.json", name)
		}
		m := readLang(t, name)
		if m["_language"] == "" || m["_english"] == "" {
			t.Errorf("lang/%s: needs \"_language\" (its own name) and \"_english\" (the name in English)", name)
		}
		var unknown []string
		missing := 0
		for k, v := range m {
			if strings.HasPrefix(k, "_") {
				continue
			}
			if _, ok := en[k]; !ok {
				unknown = append(unknown, k)
			}
			if strings.TrimSpace(v) == "" {
				t.Errorf("lang/%s: empty text for %q (leave the key out instead)", name, k)
			}
		}
		for k := range en {
			if _, ok := m[k]; !ok && !strings.HasPrefix(k, "_") {
				missing++
			}
		}
		sort.Strings(unknown)
		for _, k := range unknown {
			t.Errorf("lang/%s: key %q is not in lang/en.json (typo, or the English text changed)", name, k)
		}
		if missing > 0 {
			t.Logf("lang/%s: %d texts not translated yet (they show in English)", name, missing)
		}
	}
	for code := range listed {
		if _, err := fs.Stat(Files, "lang/"+code+".json"); err != nil {
			t.Errorf("lang/index.json lists %q but lang/%s.json is missing", code, code)
		}
	}

	// The page passes the description of every model ("for" in rules.json) to t() too.
	var rules struct {
		Models []struct{ ID, For string }
	}
	if b, err = fs.ReadFile(Files, "rules.json"); err == nil {
		err = json.Unmarshal(b, &rules)
	}
	if err != nil {
		t.Fatalf("rules.json: %v", err)
	}
	for _, m := range rules.Models {
		if _, ok := en[m.For]; m.For != "" && !ok {
			t.Errorf("rules.json: \"for\" of %s, %q, is missing from lang/en.json", m.ID, m.For)
		}
	}

	// Every literal t("...") in app.js and t('...') in index.html must be in en.json.
	for _, src := range []struct {
		file string
		re   *regexp.Regexp
	}{
		{"app.js", regexp.MustCompile(`\bt\("((?:[^"\\]|\\.)*)"\)`)},
		{"index.html", regexp.MustCompile(`\bt\('((?:[^'\\]|\\.)*)'\)`)},
	} {
		b, err := fs.ReadFile(Files, src.file)
		if err != nil {
			t.Fatal(err)
		}
		for _, m := range src.re.FindAllStringSubmatch(string(b), -1) {
			k := strings.NewReplacer(`\'`, `'`, `\"`, `"`).Replace(m[1])
			if _, ok := en[k]; !ok {
				t.Errorf("%s uses t(%q), which is missing from lang/en.json", src.file, k)
			}
		}
	}
}

// Technical names stay in English in every language, as on the pages of the models and in ComfyUI (user, 2026-12-25).
func TestTechnicalNames(t *testing.T) {
	files, _ := fs.Glob(Files, "lang/*.json")
	for _, f := range files {
		name := strings.TrimPrefix(f, "lang/")
		if name == "index.json" {
			continue
		}
		m := readLang(t, name)
		for _, k := range []string{"Denoise", "Negative prompt", "Negative", "Text encoder", "Tokenizer", "Connectors", "Unconditional model", "Diffusion model", "Preview decoder", "Backend", "Sampling", "Inpaint", "Outpaint", "Edit", "Rotation group", "Soft edge", "Lineart", "Scribble", "Depth", "Pose", "Gray", "MLSD", "LoRA", "ControlNet", "VAE", "CFG", "Seed", "IMG2IMG", "Upscale", "Upscaler"} {
			if m[k] != k {
				t.Errorf("lang/%s: %q is a technical name and is not translated, got %q", name, k, m[k])
			}
		}
	}
}
