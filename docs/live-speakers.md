# Speakers while speaking

Written 2026-11-30: a design and a measured prototype, then the same on
the GPU (*On the GPU*), for telling speakers
apart *during* a live transcription on `/v1/realtime`, not only once the
take is over. It is step 6 of [the diarization plan](diarization-plan.md)
(*Live labels*), on Nemotron-3-Diarization's streaming mode, as that plan
chose.

## What is built

- **`nemotron::Stream`**: Nemotron's chunked loop over audio as it
  arrives. The spectrogram is made a frame at a time once its window's
  last sample has come; whole 80 ms steps wait until a chunk and its
  look-ahead are there, and are then read with the speaker cache and FIFO
  before them, exactly as the offline loop reads a file. The offline
  `diarize` is now this stream at the offline sizes, pushed a file in
  27 s pieces: `kvad diarize` writes the same RTTM to the byte as
  before.
- **`Live` times its settled words** when the request asks for words: one
  more decoder pass over the window's settled text through the alignment
  heads (`align::token_frames`, the file path's arithmetic), each word
  from its first token's start to the next word's. The words are `Live`'s
  own, its settled tokens grouped as it settles them, so an update's words
  joined are its settled text to the letter. (The first version dealt the
  alignment pass's own words to the update, which group differently: a
  word could straddle what was settled before and now, and its tail was
  never in a speaker run. The phone, which checks that the runs are the
  deltas, showed a stray "k" and a closing "en.". Punctuation settled after
  its word goes with the word's speaker.) `Update::words`.
- **`speakers::Labels`**: the stream's probabilities, and the settled
  words waiting for a speaker. A word is labelled by the offline rule
  (`speaker_of`: most covered, else the nearest turn within half a
  second, else the speaker before) once the probabilities reach half a
  second past its end, so the rule has everything it reads. Names are
  `A`, `B`, … in the order the session first heard them.
- **`/v1/realtime`, behind `session.kvad.speakers: true`** in
  `session.update`. Nemotron hears each update's audio on the CPU while
  Whisper decodes it on the GPU, and every settled run of one speaker's
  words goes out as Kvad's own event:

  ```json
  {"type": "kvad.transcription.speaker", "item_id": "item_1",
   "speaker": "B", "text": " Takk. Før vi begynner,", "start": 7.3, "end": 9.1,
   "kvad": {"offset": 153600}}
  ```

  The deltas are unchanged. The speaker events' `text`, joined in order,
  is the settled text again, so a client paints the labelled prefix and
  shows the rest unlabelled; `start` and `end` are seconds since the
  session began. They are settled events: logged, and sent again to a
  reconnect like the deltas. A commit labels whatever waits by what is
  known then.
- **`crates/gpu/examples/live_speakers.rs`** measures all of it.

## Why labels stay stable

The diart design in the plan has labels that may change: online clustering
renames speakers, and a `speakers` event would have to say "C is now A".
Nemotron needs none of that. Its output channels are numbered by arrival,
and the **speaker cache** (the 264 steps of each speaker's clearest
speech, read before every chunk) is what keeps a voice on its channel from
one chunk to the next. A frame's probabilities, once given, never change.
So a label is given once and is final, the same promise the settled text
makes, and the only wait is for the audio after a word.

What can still go wrong is the model's own error: a voice put on a new
channel, or two voices on one. Those are wrong labels, not changing ones;
they are what DER and WDER below count.

## Measured

On an M5 Max (18 cores), 2026-11-30, nothing else running but an idle
kvad-serve. The recording is a synthetic Norwegian meeting from
`scripts/dialogue.py` (three `say` voices pitched apart, 20 turns, one
overlap, 85.9 s), whose reference is exact. It is an easy recording: it
says the arithmetic and the stream are right and what they cost, not how
good the labels are on a real meeting. NB Samtale (the plan's set) was not
on this machine.

### Nemotron's stream alone, on the CPU

Pushed a second at a time as fast as it goes; f32 from the last of three
runs (they agreed within 5%), q8 from one; the first f32 run, taken while a build ran, is not among them. *ms a push* is min / median
/ p90 / max; *s/s* is seconds of work for each second of audio, all 18
cores; *latency* is the longest a frame waits for its probabilities,
(chunk + look-ahead) × 80 ms.

| chunk + right | latency | FIFO | f32 ms a push | f32 s/s | q8 s/s | DER full | DER fair |
|---|---|---|---|---|---|---|---|
| offline | — | 40 | — | 0.04 | 0.04 | 2.0 | 0.8 |
| 6 + 7 (the card's) | 1.04 s | 264 | 1/1267/1662/2804 | **1.21** | 0.99 | 2.5 | 1.4 |
| 13 + 7 | 1.60 s | 264 | 1/668/887/1002 | 0.62 | 0.46 | 2.6 | 1.5 |
| **25 + 7** | 2.56 s | 264 | 1/2/831/1000 | **0.33** | 0.25 | 2.7 | 1.6 |
| 13 + 7 | 1.60 s | 40 | 1/525/595/788 | 0.47 | 0.35 | 2.9 | 1.8 |
| 25 + 7 | 2.56 s | 40 | 1/2/600/659 | 0.25 | 0.19 | 3.0 | 1.8 |
| 13 + 7 | 1.60 s | 0 | 1/490/532/600 | 0.44 | 0.34 | 3.2 | 2.0 |

No speaker was confused at any setting; the DER is missed speech and false
alarm at turn edges.

- **The card's 1.04 s setting does not keep up on the CPU** (1.21 s of
  work a second). Every run
  reads the whole speaker cache and FIFO again, 264 + 264 steps, before
  its 6 new ones: about 540 steps through 31 blocks, ~650 ms on all
  cores, twice a second. The cost is the prefix, not the chunk, so it
  falls almost in proportion as the chunk grows.
- **25 + 7 is the default** (`speakers::LIVE_CHUNK`, `LIVE_RIGHT`): a
  third of the CPU, 0.2 points of DER over the card's setting. The
  latency it adds hides behind the text's own: a word settles 1.5–3 s
  after it is spoken (LocalAgreement-2), and its label needs the audio
  half a second after it anyway.
- **A shorter FIFO** saves less than a longer chunk and costs more DER.
- **q8** saves a quarter at the same DER; the server keeps f32 for now
  because the offline path shares the loaded model.

### Beside live Whisper

The recording played in at real time, a `Live` update a second on
NbAiLab/nb-whisper-small at gpu-q8 (Norwegian, words timed), run twice:
Whisper alone, then with the stream (25 + 7, f32) hearing each second on
another thread at the same time, as the server runs them. Milliseconds,
min / median / p90 / max:

| | Whisper update | stream run |
|---|---|---|
| Whisper alone | 122 / 174 / 474 / 675 | — |
| with the stream | 123 / 172 / 494 / 619 | 2 / 23 / 760 / 958 |

(Two runs; the other gave 172 / 483 alone and 172 / 489 with, median and
p90.)

- **Whisper does not notice.** Its median and p90 are the same with the
  stream beside it: Whisper waits on the GPU, Nemotron on the CPU, and
  each update's stream run finishes in about the time Whisper's does.
- **Labels follow the text by 1.4 s** (median after the word settled; p90
  2.0 s, max 3.5 s), and 60 of 229 words were labelled at the update that
  settled them. Since the text itself settles 1.5–3 s after it is said, a
  label shows about 3–4 s after the word is spoken.
- **They are right**: WDER 0.4% and cpWER 1.3% against WER 0.9% over the
  230 reference words. The one wrong label is at the one place Whisper
  dropped a word: "Notert." (B) was never written, and "Det" of C's
  "Det skal jeg gjøre" went to B, its time a little early, by the rule's
  nearest-turn reach of half a second. The offline path makes the same
  kind of error at turn edges.

The transcript as labelled live:

```text
A: Hei, alle sammen, og velkommen til ukas prosjektmøte, vi har tre saker på agendaen i dag.
B: Takk. Før vi begynner kan jeg ta en kort oppdatering om leveransen fra forrige uke.
A: Ja, selvfølgelig, bare kjør på.
B: Vi fikk levert den første versjonen av appen på fredag og tilbakemeldingene fra testgruppen har stort sett vært positive.
C: Det høres bra ut, men jeg så at noen klaget på at innloggingen tar for lang tid.
…
B: Det
C: skal jeg gjøre.
A: Da er vi ferdige for i dag, takk for et godt møte, alle sammen.
```

### Through the server

The same recording sent to a scratch `kvad-serve` (the worktree's build,
its own data directory, `auth.mode = "none"`) over `/v1/realtime` at real
time, a tenth of a second a frame, with `kvad: {speakers: true}`: every
one of the 20 turns came out on the right speaker, and the speaker
events' text joined was the deltas' to the character (1180 of 1180). Sent
at four times real time the session fell more than a minute behind and
was ended (`too_far_behind`), as any live session that fast would be.

### Two things found on the way

- **The last word an update settles can be timed to the end of its
  window.** The alignment pass reads only the settled text, and with
  nothing written after the last word, the end-of-text token's start is
  wherever speech stops being heard: "det" of "Ja, det stemmer" came out
  31.0–35.6 s and went to the next speaker. Timing the partial along with
  the settled text fixes the time, but a word the two share is then dealt
  to both, and words doubled ("kort kort", WER 0.9 → 2.2). So `Labels`
  judges a word by at most its first second instead (`LONGEST_WORD`),
  which is where its start, the sure part, is.
- **A frame whose window reaches past the audio received** cannot be made
  yet: the stream makes a spectrogram frame only once the 200 samples
  after its centre have come, so its frames are the offline path's, not
  zero-padded guesses.

## On the GPU

Added the same day (`kvad_gpu::diarize`): Nemotron's 31 blocks in candle,
behind `nemotron::Encoder`, with the spectrogram, the embedding, the
speaker cache and the head left on the host. A run uploads its steps and
reads back what they became. `kvad-serve` loads it this way, in f16,
wherever there is Metal; the `kvad` CLI, which has no GPU, keeps the CPU's.

**Agreement** (`diarize::tests::the_gpu_encoder_agrees_with_the_cpu`, the
encoder's output against the CPU's on the same 376 steps, largest gap over
largest value): f32 2·10⁻⁶, f16 1.5·10⁻³, q8 2·10⁻², with a run whose last
30 rows are past the recording the same.

**The stream alone**, as the CPU table above (s/s is seconds of work a
second of audio; the CPU's f32 beside it):

| chunk + right | FIFO | CPU f32 | GPU f32 | GPU f16 | GPU q8 | DER full (any GPU) |
|---|---|---|---|---|---|---|
| offline | 40 | 0.04 | 0.003 | | | 2.0 |
| **6 + 7** | 264 | 1.21 | 0.071 | **0.045** | 0.051 | 2.5 |
| 13 + 7 | 264 | 0.62 | 0.034 | 0.022 | 0.025 | 2.6 |
| 25 + 7 | 264 | 0.33 | 0.019 | 0.012 | 0.014 | 2.7 |

A run of ~540 steps is 23 ms in f16, against ~650 ms on all the CPU's
cores. f16 is the fastest and gives the CPU's turns, so it is the server's
precision; q8 is slower here, its blocks' arithmetic being f32 at these
widths.

**So the live stream is at the card's setting on the GPU**
(`speakers::live_sizes`: 6 + 7 with the blocks elsewhere, 25 + 7 on the
CPU). Beside live Whisper (nb-whisper-small, gpu-q8), the same recording
played in at real time, milliseconds min / median / p90 / max:

| | Whisper update | stream run | label after settling | at the settling update |
|---|---|---|---|---|
| Whisper alone | 125 / 175 / 474 / 570 | — | — | — |
| CPU stream, 25 + 7 | 123 / 172 / 494 / 619 | 2 / 23 / 760 / 958 | median 1.4 s, p90 2.0 s | 60 of 229 |
| GPU stream, 6 + 7, f16 | 116 / 208 / 529 / 609 | 11 / 155 / 191 / 226 | **median 0**, p90 1.0 s | **154 of 229** |

- **Labels now come with the text.** Two thirds of the words are
  labelled by the update that settles them, and the rest within a second.
- **It costs Whisper about 30 ms an update.** The two take turns at the
  device (`common::alone`: candle's Metal is not safe for two threads),
  so each waits for the other: Whisper's median 175 → 208 ms, the
  stream's two runs 46 → 155 ms. Both are well inside the second an
  update has. On the CPU, Whisper did not notice the stream, and the
  labels came 1.4 s later.
- **The labels are the same**: WDER 0.4%, cpWER 1.3%, WER 0.9%, the one
  wrong label the same word. Through a scratch `kvad-serve` at real
  time, every turn on the right speaker again, the speaker events' text
  the deltas' to the character (1183 of 1183).

What is left of the cost is the prefix: every run reads the 528 steps of
cache and FIFO again for its 6 new ones, because its rotary positions
restart at every chunk and its attention is bidirectional, so the keys
and values cannot be kept as a decoder keeps them. At 23 ms a run it is
not worth changing.

## Left out

- **The phone's labels are plain text** (`A: …`), not bold as the web's. Both clients draw them (the web's mic
  tab and Kvad for iPhone's Speak, each by its Speakers switch): a
  paragraph a turn, `A: …`, and the settled text not yet labelled after
  it. The phone keeps the take's text so, labels and all; a session the
  server lets go of mid-take names its speakers from A again.
- **Memory accounting**: the diarizer is held outside the resident
  models' accounting, as the offline path already holds it: ~400 MB on
  the host, whose blocks sit idle once the GPU has its own 200 MB of f16.
- **Long sessions** keep every frame's probabilities (3 MB an hour);
  trimming behind the oldest waiting word is noted in the code.
- **Real meetings.** The numbers above are a synthetic recording's. The
  next measurement is `live_speakers` on NB Samtale's recordings beside
  the offline WDER of 1.7%, with the plan's bound: settled labels within
  5 points of the offline path.
