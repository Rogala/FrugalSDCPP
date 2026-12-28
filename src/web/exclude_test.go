package web

import (
	"encoding/json"
	"io/fs"
	"regexp"
	"testing"

	"frugalsdcpp/internal/convert"
)

// The Quantization tab shows the list of layers the converter keeps in float: it must be the converter's own.
func TestDefaultExclude(t *testing.T) {
	b, err := fs.ReadFile(Files, "app.js")
	if err != nil {
		t.Fatal(err)
	}
	m := regexp.MustCompile(`const DEFAULT_EXCLUDE = (".*");`).FindSubmatch(b)
	var got string
	if m == nil || json.Unmarshal(m[1], &got) != nil || got != convert.DefaultExclude {
		t.Errorf("app.js: %q, the converter: %q", got, convert.DefaultExclude)
	}
}
