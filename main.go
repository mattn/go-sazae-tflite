// Command go-sazae-tflite predicts the hand Sazae-san will play in next
// week's janken from the last three broadcasts, with the trained TensorFlow
// Lite model, and tells you what to play against her.
//
// With no arguments it reads the broadcast history (data/sazae.csv, see
// cmd/fetch) and predicts the hand after the most recent broadcast. It can
// also be given the last three hands explicitly, oldest first.
package main

import (
	"flag"
	"fmt"
	"log"
	"os"

	"github.com/mattn/go-tflite"

	"github.com/mattn/go-sazae-tflite/sazae"
	"github.com/mattn/go-sazae-tflite/xnnpack"
)

func argmax(v []float32) int {
	best := 0
	for i, x := range v {
		if x > v[best] {
			best = i
		}
	}
	return best
}

func main() {
	modelPath := flag.String("model", "sazae_model.tflite", "path to model file")
	dataPath := flag.String("data", "data/sazae.csv", "broadcast history CSV (see cmd/fetch)")
	all := flag.Bool("all", false, "print the probability of every hand, not just the winner")
	flag.Parse()

	var hands [sazae.Window]int
	switch flag.NArg() {
	case 0:
		recs, err := sazae.Load(*dataPath)
		if err != nil {
			log.Fatalf("%v (run `go run ./cmd/fetch` first, or give the last %d hands as arguments)", err, sazae.Window)
		}
		if len(recs) < sazae.Window {
			log.Fatalf("%s: want at least %d broadcasts", *dataPath, sazae.Window)
		}
		for i := range hands {
			r := recs[len(recs)-sazae.Window+i]
			hands[i] = r.Hand
			fmt.Printf("%s: %s\n", r.Date.Format("2006-01-02"), sazae.Names[r.Hand])
		}
	case sazae.Window:
		for i, arg := range flag.Args() {
			h, err := sazae.Parse(arg)
			if err != nil {
				log.Fatal(err)
			}
			hands[i] = h
		}
	default:
		fmt.Fprintf(os.Stderr, "usage: go-sazae-tflite [-model sazae_model.tflite] [-all] [<hand> <hand> <hand>]\n")
		fmt.Fprintf(os.Stderr, "give the last %d hands oldest first (グー, チョキ or パー), or nothing to use %s\n", sazae.Window, *dataPath)
		os.Exit(2)
	}

	model := tflite.NewModelFromFile(*modelPath)
	if model == nil {
		log.Fatal("cannot load model")
	}
	defer model.Delete()

	options := tflite.NewInterpreterOptions()
	defer options.Delete()
	if d := xnnpack.New(); d != nil {
		defer d.Delete()
		options.AddDelegate(d)
	}

	interpreter := tflite.NewInterpreter(model, options)
	if interpreter == nil {
		log.Fatal("cannot create interpreter")
	}
	defer interpreter.Delete()

	if interpreter.AllocateTensors() != tflite.OK {
		log.Fatal("cannot allocate tensors")
	}

	x := sazae.Encode(hands)
	interpreter.GetInputTensor(0).CopyFromBuffer(&x[0])
	if interpreter.Invoke() != tflite.OK {
		log.Fatal("cannot invoke interpreter")
	}
	p := interpreter.GetOutputTensor(0).Float32s()
	label := argmax(p)
	fmt.Printf("次のサザエさんの手: %s (%.1f%%) → 出すべき手: %s\n",
		sazae.Names[label], p[label]*100, sazae.Names[sazae.Beats(label)])
	if *all {
		for i, name := range sazae.Names {
			fmt.Printf("  %-6s %5.1f%%\n", name, p[i]*100)
		}
	}
}
