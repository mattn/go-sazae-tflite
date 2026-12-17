# go-sazae-tflite

> **This repository is archived.** TensorFlow Lite has been succeeded by
> LiteRT, and this project now lives on as
> [go-sazae-litert](https://github.com/mattn/go-sazae-litert), which runs the
> same model with [go-litert](https://github.com/mattn/go-litert) and
> builds without cgo.

Predict the hand Sazae-san will play in next week's janken (rock-paper-
scissors at the end of every サザエさん episode) with a neural network, in Go
only — and get told what to play against her.

A sibling project of
[go-fizzbuzz-tflite](https://github.com/mattn/go-fizzbuzz-tflite),
[go-kani-tflite](https://github.com/mattn/go-kani-tflite) and
[go-iris-tflite](https://github.com/mattn/go-iris-tflite): the model is
trained in pure Go with a hand-written backprop/Adam implementation — no
Python and no TensorFlow — and the `.tflite` flatbuffer is generated directly
from Go, then run with [go-tflite](https://github.com/mattn/go-tflite).

## How it works

1. `cmd/fetch` scrapes the broadcast history — 1500+ hands since 1996 — from
   the [Sazaesan-janken laboratory](http://park11.wakwak.com/~hkn/)
   (サザエさんじゃんけん研究所, recording since 1991), one small Shift_JIS
   page per year, into `data/sazae.csv`.
2. `cmd/train` turns the history into (last 3 hands → next hand) samples —
   the laboratory's own pattern tables use the same three-hand horizon — and
   trains dense(9→16) tanh, dense(16→3) softmax, 211 parameters. The hands
   are not uniform (チョキ is historically the most common) and not
   independent, which is what the network learns to exploit.
3. The command feeds the last three broadcasts through the model with
   go-tflite and recommends the winning counter-hand.

Evaluated chronologically — trained on 1996-2020, tested on the newest 20%
of broadcasts (2020-2026, never seen in training):

| predictor                        | accuracy |
|----------------------------------|---------:|
| guessing uniformly               |    33.3% |
| always チョキ (most common hand) |    35.5% |
| first-order Markov chain         |    41.7% |
| the network                      |    54.4% |

## Usage

Requires `libtensorflowlite_c.so` (see go-tflite for how to build it).

```
$ go run ./cmd/fetch     # scrape data/sazae.csv (not distributed here)
1996: 52 broadcasts
...
2026: 31 broadcasts
wrote data/sazae.csv (1536 broadcasts, 1996-01-07 〜 2026-08-09)

$ go run ./cmd/train     # optional: sazae_model.tflite is checked in
data: 1536 broadcasts 1996-01-07 〜 2026-08-09 (グー 496, チョキ 539, パー 501)
model: dense(9->16) tanh, dense(16->3) softmax, 211 params
baseline always-チョキ: 35.5% on the last 307 broadcasts
baseline markov-1: 41.7%
network: 54.4% (185ms)
final training: 55.4% on its own data (242ms)
wrote sazae_model.tflite

$ go run .               # predict next week from the latest broadcasts
2026-07-26: グー
2026-08-02: パー
2026-08-09: グー
次のサザエさんの手: チョキ (71.7%) → 出すべき手: グー
```

The last three hands can also be given explicitly, oldest first, in Japanese
(グー/チョキ/パー) or romaji (gu/choki/pa); `-all` prints the probability of
every hand:

```
$ go run . -all グー チョキ パー
```

## Data

The broadcast history is recorded and published by the
[Sazaesan-janken laboratory](http://park11.wakwak.com/~hkn/), who have been
watching every episode since 1991 — this project would not exist without
their work. The scraped CSV is deliberately **not** redistributed in this
repository; run `go run ./cmd/fetch` once to build it locally (the scraper
pauses between its ~30 small page fetches). Only the trained 211-parameter
model is checked in.

## License

MIT (the code; the broadcast history belongs to its recorders, see above)

## Author

Yasuhiro Matsumoto (a.k.a. mattn)
