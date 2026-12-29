package api

import (
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

// A page of another site must not change anything here; our own page, at any address of this PC, and programs may.
func TestCrossOrigin(t *testing.T) {
	const own, lan = "127.0.0.1:7650", "192.168.0.7:7650"
	for _, c := range []struct {
		name, method, host, origin, site string
		refused                          bool
	}{
		{"another site", "POST", own, "https://example.com", "cross-site", true},
		{"another site, old browser", "POST", own, "https://example.com", "", true},
		{"a file or a sandboxed page", "POST", own, "null", "", true},
		{"another program of this PC", "POST", own, "http://127.0.0.1:8188", "same-site", true},
		{"our page", "POST", own, "http://" + own, "same-origin", false},
		{"our page, old browser", "POST", own, "http://" + own, "", false},
		{"our page from another device, http", "POST", lan, "http://" + lan, "", false},
		{"a program", "POST", own, "", "", false},
		{"reading", "GET", own, "", "cross-site", false},
	} {
		for _, path := range []string{"update/start", "update/check", "engine", "engine/build", "engine/folders", "engine/threads", "sdcpp/download",
			"generate", "generate/video", "upscale", "save", "quant/convert", "quant/cancel", "video/x", "jobs/1/cancel"} {
			if !c.refused {
				path = "no-such-thing" // past the check, and nothing starts
			}
			r := httptest.NewRequest(c.method, "http://"+c.host+"/api/"+path, strings.NewReader("{}"))
			if c.origin != "" {
				r.Header.Set("Origin", c.origin)
			}
			if c.site != "" {
				r.Header.Set("Sec-Fetch-Site", c.site)
			}
			w := httptest.NewRecorder()
			new(Server).ServeHTTP(w, r)
			if got := w.Code == http.StatusForbidden; got != c.refused {
				t.Errorf("%s: %s: %d", c.name, path, w.Code)
			}
		}
	}
}
