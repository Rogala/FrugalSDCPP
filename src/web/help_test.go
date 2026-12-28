package web

import (
	"encoding/json"
	"io/fs"
	"reflect"
	"regexp"
	"sort"
	"strings"
	"testing"
)

// The help is one file per language, help/<code>.html. Each must have the chapters, the lists and tables, and the button
// names [[...]] of the English one, and every button name must be a text of the interface. A link is allowed only in the one
// form below (a new tab), and must be the same in every language.
func TestHelp(t *testing.T) {
	tags, names := regexp.MustCompile(`</?\w+(?: id="\w+")?>|<a href="https://[^"<>]+" target="_blank" rel="noopener">`), regexp.MustCompile(`\[\[(.+?)\]\]`)
	block := regexp.MustCompile(`^</?(h2|h3|p|ul|ol|li|table|tr|th|td)\b`)
	read := func(code string) (blocks, inline, buttons []string) {
		b, err := fs.ReadFile(Files, "help/"+code+".html")
		if err != nil {
			t.Fatal(err)
		}
		for _, x := range tags.FindAllString(string(b), -1) {
			if block.MatchString(x) {
				blocks = append(blocks, x)
			} else {
				inline = append(inline, x)
			}
		}
		for _, m := range names.FindAllStringSubmatch(string(b), -1) {
			buttons = append(buttons, m[1])
		}
		if strings.Count(string(b), "<") != len(blocks)+len(inline) {
			t.Errorf("help/%s.html: a tag that the help does not use", code)
		}
		sort.Strings(inline)
		sort.Strings(buttons)
		return blocks, inline, buttons
	}
	blocks, inline, buttons := read("en")
	en := readLang(t, "en.json")
	for _, k := range buttons {
		if _, ok := en[k]; !ok {
			t.Errorf("help/en.html: [[%s]] is not a text of the interface (lang/en.json)", k)
		}
	}
	b, _ := fs.ReadFile(Files, "lang/index.json")
	var list []langEntry
	if err := json.Unmarshal(b, &list); err != nil {
		t.Fatal(err)
	}
	for _, l := range list {
		bl, in, bu := read(l.Code)
		if !reflect.DeepEqual(bl, blocks) {
			t.Errorf("help/%s.html: chapters, lists or tables differ from help/en.html", l.Code)
		}
		if !reflect.DeepEqual(in, inline) {
			t.Errorf("help/%s.html: <b>, <i>, <code>, <kbd> or links differ from help/en.html", l.Code)
		}
		if !reflect.DeepEqual(bu, buttons) {
			t.Errorf("help/%s.html: the button names [[...]] differ from help/en.html", l.Code)
		}
	}
}
