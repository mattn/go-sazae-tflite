// Command fetch scrapes the Sazae-san janken broadcast history from the
// Sazaesan-janken laboratory (サザエさんじゃんけん研究所, since 1991) and
// writes it as data/sazae.csv, one "YYYY-MM-DD,hand" line per broadcast.
//
// The laboratory publishes one page per year (result1996.htm and later) with
// an identical Shift_JIS table layout: month, day, their forecast, their own
// hand, the hand Sazae-san actually played, and the outcome. Only the date
// and the actual hand are kept. Please be nice to their server — the scraper
// pauses between page fetches and this command normally needs to run once.
package main

import (
	"flag"
	"fmt"
	"io"
	"log"
	"net/http"
	"os"
	"regexp"
	"strconv"
	"time"

	"golang.org/x/text/encoding/japanese"

	"github.com/mattn/go-sazae-tflite/sazae"
)

const baseURL = "http://park11.wakwak.com/~hkn"

// firstYear is the first year the laboratory publishes as a per-broadcast
// table. They have recorded hands since 1991-11-10, but 1991-1995 exist only
// in aggregate form.
const firstYear = 1996

// row matches one broadcast line of a resultYYYY.htm table. The cells are
// month, day, forecast, own hand, actual hand, outcome; only the actual hand
// (5th cell) is captured. Anniversary specials play janken twice, annotating
// each cell with (1回目)/(2回目), hence the optional parenthesized prefix.
var row = regexp.MustCompile(`^<TD ALIGN=RIGHT>(\d+)</TD><TD ALIGN=RIGHT>(\d+)</TD><TD ALIGN=RIGHT>[^<]*</TD><TD ALIGN=RIGHT>[^<]*</TD><TD ALIGN=RIGHT>(?:（[^）]*）|\([^)]*\))?(グー|チョキ|パー)</TD>`)

func fetchYear(year int) ([]sazae.Record, error) {
	url := fmt.Sprintf("%s/result%d.htm", baseURL, year)
	req, err := http.NewRequest("GET", url, nil)
	if err != nil {
		return nil, err
	}
	req.Header.Set("User-Agent", "go-sazae-tflite (+https://github.com/mattn/go-sazae-tflite)")
	res, err := http.DefaultClient.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode != http.StatusOK {
		return nil, fmt.Errorf("%s: %s", url, res.Status)
	}
	body, err := io.ReadAll(japanese.ShiftJIS.NewDecoder().Reader(res.Body))
	if err != nil {
		return nil, err
	}

	var recs []sazae.Record
	for _, line := range regexp.MustCompile(`\r?\n`).Split(string(body), -1) {
		m := row.FindStringSubmatch(line)
		if m == nil {
			continue
		}
		month, _ := strconv.Atoi(m[1])
		day, _ := strconv.Atoi(m[2])
		hand, err := sazae.Parse(m[3])
		if err != nil {
			return nil, err
		}
		recs = append(recs, sazae.Record{
			Date: time.Date(year, time.Month(month), day, 0, 0, 0, 0, time.UTC),
			Hand: hand,
		})
	}
	if len(recs) == 0 {
		return nil, fmt.Errorf("%s: no broadcast rows found", url)
	}
	return recs, nil
}

func main() {
	output := flag.String("o", "data/sazae.csv", "output CSV file")
	flag.Parse()

	var recs []sazae.Record
	for year := firstYear; year <= time.Now().Year(); year++ {
		rs, err := fetchYear(year)
		if err != nil {
			log.Fatal(err)
		}
		fmt.Printf("%d: %d broadcasts\n", year, len(rs))
		recs = append(recs, rs...)
		time.Sleep(time.Second)
	}

	f, err := os.Create(*output)
	if err != nil {
		log.Fatal(err)
	}
	for _, r := range recs {
		fmt.Fprintf(f, "%s,%s\n", r.Date.Format("2006-01-02"), sazae.Names[r.Hand])
	}
	if err := f.Close(); err != nil {
		log.Fatal(err)
	}
	fmt.Printf("wrote %s (%d broadcasts, %s 〜 %s)\n", *output, len(recs),
		recs[0].Date.Format("2006-01-02"), recs[len(recs)-1].Date.Format("2006-01-02"))
}
