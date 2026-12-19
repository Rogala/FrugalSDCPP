// Package web holds the browser UI, embedded into the FrugalSDCPP binary.
package web

import "embed"

//go:embed *.html *.css *.js *.png vendor styles lang
var Files embed.FS
