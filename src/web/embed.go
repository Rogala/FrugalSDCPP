// Package web holds the browser UI, embedded into the FrugalSDCPP binary.
package web

import "embed"

//go:embed *.html *.css *.js *.png rules.json vendor styles lang help
var Files embed.FS
