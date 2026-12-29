// Command FrugalSDCPP is the engine front end. For now it provides the convrot tools:
//
//	FrugalSDCPP convert -mode int8|int4|mixed [-group 256] [-exclude REGEX] <in.safetensors> <out.safetensors>
//	FrugalSDCPP compare [-match REGEX] [-v] <a.safetensors> <reference.safetensors>
//	FrugalSDCPP ui [-addr 127.0.0.1:7650] [-dir FOLDER] [-config config.json] [-open=false]
//	FrugalSDCPP                      (no arguments: the same as "FrugalSDCPP ui", for a double click)
package main

import (
	"flag"
	"fmt"
	"math"
	"os"
	"regexp"

	"frugalsdcpp/internal/convert"
	"frugalsdcpp/internal/version"
)

func usage() {
	fmt.Fprintf(os.Stderr, `usage:
  FrugalSDCPP convert [flags] <in.safetensors> <out.safetensors>
      Converts a bf16/fp16/fp32/fp8/nvfp4 model into ComfyUI-compatible convrot
      weights that stable-diffusion.cpp and ComfyUI load directly.

  FrugalSDCPP compare [flags] <a.safetensors> <reference.safetensors>
      Dequantizes every linear layer present in both files and reports how close
      they are (relative error, cosine, share of identical int8 codes).

  FrugalSDCPP ui [flags]
      Serves the browser UI on http://127.0.0.1:7650/ and opens it in the browser.
      With an "engine" part in config.json it starts sd-server and Create, IMG2IMG,
      Inpaint, Outpaint and ControlNet (with engine.control_net) generate for real;
      Quantization converts and compares model files. config.json is looked for in the current
      folder, then next to FrugalSDCPP.exe.

  FrugalSDCPP version
      Prints the version.

  FrugalSDCPP
      Without arguments: the same as "FrugalSDCPP ui" (so a double click starts the UI).
`)
}

func main() {
	if len(os.Args) < 2 {
		runUI(nil)
		return
	}
	switch os.Args[1] {
	case "convert":
		runConvert(os.Args[2:])
	case "compare":
		runCompare(os.Args[2:])
	case "version": // asked by an older version before this one takes its place
		fmt.Println(version.Version)
	case "ui":
		runUI(os.Args[2:])
	default:
		usage()
		os.Exit(2)
	}
}

func runConvert(args []string) {
	fs := flag.NewFlagSet("convert", flag.ExitOnError)
	mode := fs.String("mode", "int8", "target precision: int8, int4 (convrot_w4a4) or mixed (MLP in int4, the rest in int8)")
	group := fs.Int("group", 256, "convrot group size (4, 16, 64 or 256)")
	exclude := fs.String("exclude", convert.DefaultExclude, "regular expression of layer names kept in floating point")
	fs.Usage = func() { usage(); fs.PrintDefaults() }
	_ = fs.Parse(args)
	if fs.NArg() != 2 {
		fs.Usage()
		os.Exit(2)
	}
	re, err := regexp.Compile(*exclude)
	if err != nil {
		fmt.Fprintln(os.Stderr, "invalid -exclude:", err)
		os.Exit(2)
	}
	src, dst := fs.Arg(0), fs.Arg(1)
	if src == dst {
		fmt.Fprintln(os.Stderr, "input and output must be different files")
		os.Exit(2)
	}
	stats, err := convert.Convert(src, dst, convert.Options{
		Mode: convert.Mode(*mode), Group: *group, Exclude: re,
		Log: func(f string, a ...any) { fmt.Printf(f+"\n", a...) },
	})
	if err != nil {
		os.Remove(dst)
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	fmt.Printf("done in %s: %d int8 layers, %d int4 layers, %d tensors kept; %.2f GB -> %.2f GB\n",
		stats.Elapsed.Round(1e9), stats.Int8Layers, stats.Int4Layers, stats.KeptTensors,
		float64(stats.InBytes)/1e9, float64(stats.OutBytes)/1e9)
}

func runCompare(args []string) {
	fs := flag.NewFlagSet("compare", flag.ExitOnError)
	match := fs.String("match", "", "only compare layers whose name matches this regular expression")
	verbose := fs.Bool("v", false, "print every layer")
	fs.Usage = func() { usage(); fs.PrintDefaults() }
	_ = fs.Parse(args)
	if fs.NArg() != 2 {
		fs.Usage()
		os.Exit(2)
	}
	var re *regexp.Regexp
	if *match != "" {
		var err error
		if re, err = regexp.Compile(*match); err != nil {
			fmt.Fprintln(os.Stderr, "invalid -match:", err)
			os.Exit(2)
		}
	}
	diffs, err := convert.Compare(fs.Arg(0), fs.Arg(1), re)
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	if len(diffs) == 0 {
		fmt.Println("no common linear layers")
		return
	}
	var sumRel, sumCos, sumSame float64
	minCos, maxRel := math.Inf(1), 0.0
	worst, nSame := "", 0
	for _, d := range diffs {
		if *verbose {
			same := ""
			if d.SameCodes >= 0 {
				same = fmt.Sprintf("  same int8 codes %.2f%%", d.SameCodes*100)
			}
			fmt.Printf("%-60s %5s vs %-5s  rel %.5f  cos %.6f%s\n", d.Module, d.FormatA, d.FormatB, d.RelError, d.Cosine, same)
		}
		sumRel += d.RelError
		sumCos += d.Cosine
		if d.Cosine < minCos {
			minCos, worst = d.Cosine, d.Module
		}
		maxRel = math.Max(maxRel, d.RelError)
		if d.SameCodes >= 0 {
			sumSame += d.SameCodes
			nSame++
		}
	}
	n := float64(len(diffs))
	fmt.Printf("%d layers: mean rel error %.5f (max %.5f), mean cosine %.6f (min %.6f in %s)\n",
		len(diffs), sumRel/n, maxRel, sumCos/n, minCos, worst)
	if nSame > 0 {
		fmt.Printf("identical int8 codes: %.2f%% on average over %d int8/int8 layers\n", sumSame/float64(nSame)*100, nSame)
	}
}
