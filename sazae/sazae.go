// Package sazae holds what the scraper, the trainer and the predictor share:
// the three hands, the broadcast history format, and the feature encoding.
package sazae

import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"time"
)

// Hands, in the order used as class indices everywhere.
var Names = [3]string{"グー", "チョキ", "パー"}

// Window is how many past broadcasts the model looks at to predict the next
// hand. The janken laboratory's own pattern tables track three-hand runs, so
// we give the network the same horizon.
const Window = 3

// Dim is the model input size: each of the last Window hands one-hot encoded.
const Dim = Window * len(Names)

// Beats returns the hand that wins against h.
func Beats(h int) int { return (h + 2) % 3 }

// Parse returns the class index of a hand given in Japanese (グー) or as a
// convenience in romaji (gu/choki/pa, any case).
func Parse(s string) (int, error) {
	switch strings.ToLower(s) {
	case "グー", "gu", "g", "ぐー":
		return 0, nil
	case "チョキ", "choki", "c", "ちょき":
		return 1, nil
	case "パー", "pa", "p", "ぱー":
		return 2, nil
	}
	return 0, fmt.Errorf("unknown hand %q (want グー, チョキ or パー)", s)
}

// Record is one broadcast: the date and the hand Sazae-san played.
type Record struct {
	Date time.Time
	Hand int
}

// Load reads the broadcast history CSV written by cmd/fetch: one
// "YYYY-MM-DD,hand" line per broadcast, oldest first.
func Load(path string) ([]Record, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()

	var recs []Record
	sc := bufio.NewScanner(f)
	line := 0
	for sc.Scan() {
		line++
		text := strings.TrimSpace(sc.Text())
		if text == "" {
			continue
		}
		date, hand, ok := strings.Cut(text, ",")
		if !ok {
			return nil, fmt.Errorf("%s:%d: want date,hand", path, line)
		}
		t, err := time.Parse("2006-01-02", date)
		if err != nil {
			return nil, fmt.Errorf("%s:%d: %v", path, line, err)
		}
		h, err := Parse(hand)
		if err != nil {
			return nil, fmt.Errorf("%s:%d: %v", path, line, err)
		}
		// equal dates are fine: anniversary specials play janken twice
		if n := len(recs); n > 0 && recs[n-1].Date.After(t) {
			return nil, fmt.Errorf("%s:%d: dates out of order", path, line)
		}
		recs = append(recs, Record{Date: t, Hand: h})
	}
	return recs, sc.Err()
}

// Encode one-hot encodes the last Window hands, oldest first, into a model
// input vector.
func Encode(hands [Window]int) [Dim]float32 {
	var x [Dim]float32
	for i, h := range hands {
		x[i*len(Names)+h] = 1
	}
	return x
}
