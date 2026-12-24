# Plan: text to speech

Written 2026-12-23 for [#12](https://github.com/bisand/kvad/issues/12), with
all of it built: the engine, `POST /v1/audio/speech` and `kvad speak`. The
first model is [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2),
Apache-2.0, 2.4 billion parameters and thirty languages, Norwegian among
them. Every shape was read off its `config.json` and its weights' headers,
and every rule off the `voxcpm` package. Each stage was then checked against
that package on the same input.

What it was built for is some hundreds of short lines for a game: many
voices, each the same from line to line, made ahead of time. So the
recording comes whole, and nothing here streams.

## Where it lives, and why there

On the GPU only, in `crates/gpu/src/voice.rs`, with what is asked of it and
how it is laid out for the model in `crates/llm/src/voice.rs`.

That is [the image plan](image-plan.md#the-decision-gpu-first-and-no-cpu-path-for-now)'s
decision and not [the speech plan](speech-plan.md#where-it-lives-and-why-there)'s,
for the image plan's reason. A Whisper is matmuls, and every kernel it needs
was in `tensor.rs`. This model ends in an audio VAE of dilated, grouped and
transposed convolutions up to 2048 channels wide, run at 48,000 samples a
second, and `tensor.rs` has no convolution. The rest is heavy too: every
second of sound is 6.25 patches, and each patch is two passes of a language
model, one of an encoder and twenty of a diffusion transformer. No CPU
version was written or timed. A load at a CPU backend is refused, and says
so.

It is not a `Transformer`. `voice::Speaker` is a peer of `Llm`, as `Painter`,
`Filmer` and `Transcriber` are.

## The architecture, as read off the checkpoint

`architecture: "voxcpm2"`, with no `model_type`.

| | blocks | width | MLP | sees |
|---|---|---|---|---|
| language model | 28 | 2048 | 6144 | the prompt, and every patch so far |
| residual model | 8 | 2048 | 6144 | that, beside each patch's embedding |
| diffusion transformer | 12 | 1024 | 4096 | one patch, the one before it, and the two above |
| encoder | 12 | 1024 | 4096 | one patch |

All four are the same block: RMSNorm, attention with 16 heads of 128 over 2
key and value heads, and SwiGLU. A *patch* is 4 latents of 64 numbers,
160 ms. Ten diffusion steps make one, twice each for the guidance. A head on
the language model's output says when the text is over.

The audio VAE turns 25 latents a second into 48 kHz sound, and a 16 kHz clip
into latents. It is causal, so both directions run in stretches of 64 latents
with 20 of context, and memory does not grow with the length.

## Reading the pickle without running it

The VAE comes only as `audiovae.pth`, a PyTorch pickle. A pickle is a
program, and Python's reader runs it, which is how such files carry
malware. Kvad reads it with `candle_core::pickle`, part of a dependency it
already had. That walks the pickle's opcodes and builds names, shapes and
offsets as plain data. It has no Python, looks up no function and calls
nothing, and what is not a tensor is skipped. The bytes of each tensor are then
read from the zip by offset. A name the VAE needs and does not find, or a tensor
nobody read, fails the load.

candle writes `skipping: unsupported storage type IntStorage` to stderr at
each load. That is one table of sample rates, which Kvad has as a constant.

## Verification

`scripts/voxcpm-fixtures.py` runs the reference in f32 on the CPU and keeps
its numbers, with the noise it drew. `voxcpm_agrees_with_the_reference` gives
each stage the reference's own input, so a difference is that stage's. The
largest difference at f32 on Metal, beside the largest number there is:

| stage | described voice | from a clip | of |
|---|---|---|---|
| clip → latents | | 2.0e-5 | 7.5 |
| residual model's output | 3.4e-5 | 2.4e-5 | 34 |
| each patch drawn | 3.3e-5 | 7.2e-4 | 6.8, 5.5 |
| stop scores | 9.5e-6 | 2.9e-6 | 34 |
| latents → sound | 1.3e-6 | 1.4e-6 | 0.92 |

The tokens are equal. The noise is not PyTorch's, so a seed here is not the
same recording as that seed there.

## Which precision

bf16, the weights' own. Below f32 a single patch can be far from the
reference's (0.23 to 3.3 of about 6), because ten steps of diffusion amplify
a small difference in what they follow. That is another reading of the line
and not a worse one, so it was judged by what is said. Eighteen recordings at
each precision, three characters, described and from a clip, three seeds,
written down by nb-whisper-small, against what they should say:

| | words heard wrong | time per second of speech, described | from a clip | peak footprint |
|---|---|---|---|---|
| gpu-bf16 | 22 of 249 | 0.46 s | 0.80 s | 5.9 GB |
| gpu-q8 | 22 of 249 | 0.49 s | 0.82 s | 4.5 GB |
| gpu-q4 | 25 of 249 | 0.47 s | 0.84 s | not measured alone |
| the reference, f32 | 16 of 132 | 0.6–1.3 s | | 11.6–12.7 GB |

M5 Pro, 48 GB, 2026-12-23. The first line after an install takes some 8 s
more, while Metal compiles the kernels. The errors are mostly the same few
words at every precision and in the reference: Whisper hears *førti* as
*ført i* and does not know *tverrøksa*. So the count says the precisions are
alike, not that one word in eleven is wrong.

Quantising saves memory and no time: the matrices are small beside the
attention and the number of steps. q8 is there for a machine that wants the
1.4 GB. A clip costs a fixed second or so for encoding it, twice when it has
a transcript, which is why a short line from a clip looks slow by the second.
A 56-second clip and a 1,150-character text peaked at 7.5 GB.

## Keeping a voice

The model has no named voices. A description gives the same kind of person
each time and not the same person. So a character is made in two steps:
describe the voice until one recording is right, and give that recording with
its transcript for every other line. The seed is in the answer, and the same
request with the same seed is the same recording to the byte, at the same
precision: 25 of 25, with another process at the GPU meanwhile.

## On the server

`POST /v1/audio/speech` in `crates/serve/src/voice.rs`, OpenAI's JSON.

- **A fifth kind of model.** `hub::pipeline` names a VoxCPM2 `VoxCPM2Model`
  from its config's `architecture`, `Kind::Voice` follows from that, and the
  model lists say `voice`. A chat, a picture or a transcription asked of one
  is refused before anything is loaded, and so is speech asked of another
  kind.
- **`voice` is refused unless it is `default`.** Answering to `alloy` with
  somebody else would be worse than saying there is no alloy.
  `instructions`, OpenAI's own field, is the description.
- **WAV by default, and pcm.** OpenAI's default is mp3, which needs an
  encoder. A client that asks for it is told so.
- **A clip's rules are the reference's.** A description and a transcript are
  not given together: with a transcript the model goes on from the clip, and
  there is no room in that for a description.
- **A text that runs away is tried again**, four times in all, as the
  reference does: more than six patches a token means the model has lost the
  thread. If the last one does as well, `x-kvad-finished` is `false`.
- **Nothing is kept**, neither text, clip nor sound.
- **A cancel or a hang-up stops it** after the patch under way.

## Limits

- **A long text can lose a sentence.** An 867-character story was read to its
  end in both of two tries, and each left out a sentence. The reference did in one
  of its two. A text that repeats itself is worse: six copies of a paragraph
  came out as three. Nothing in the answer tells. A line or a paragraph at a
  time is what it is good at.
- 4096 characters of text, OpenAI's limit, and 60 seconds of clip.
- No streaming, no mp3, no LoRA for a voice, and no page for it in the phone
  app. The web UI's is Text to speech, which has no seed, steps or guidance.
