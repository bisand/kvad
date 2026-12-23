#!/usr/bin/env python3
"""Reference outputs of OpenBMB's VoxCPM2, for kvad's to be compared with.

`crates/gpu/src/voice.rs` is VoxCPM2 written again in candle. Each of its
stages can be a little wrong and still produce something like speech, so
this runs the reference in f32 on the CPU and writes what each stage made:

- `audio16`: the reference clip as the audio VAE's encoder is given it,
  16 kHz mono, before padding, [samples]
- `clip`: its latents, padded on the right as a reference and on the left as
  a transcript's audio, [2, patches, 4, 64]
- for each of two requests, `design` (a described voice, no audio) and
  `clone` (a reference clip and its transcript), under that prefix:
  - `lm`: the language model's hidden states over the prompt, [rows, 2048]
  - `residual`: the residual model's over the same, [rows, 2048]
  - `mu`, `cond`, `noise`: what the diffusion transformer was given at each
    step, [steps, 2048], [steps, 64, 4] and [steps, 64, 4]
  - `latent`: what it answered, [steps, 64, 4]
  - `stop`: the stop head's two scores at each step, [steps, 2]
  - `wave`: the audio, 48 kHz, [samples]
- `meta.json`: the texts, their tokens, and the settings

Every tensor is written flat, in the order of the shape given here.

    python3.14 -m venv /tmp/voxcpm-venv
    /tmp/voxcpm-venv/bin/pip install torch torchaudio transformers einops inflect wetext \\
        modelscope huggingface-hub pydantic tqdm soundfile librosa safetensors
    /tmp/voxcpm-venv/bin/pip install --no-deps voxcpm==2.0.3
    /tmp/voxcpm-venv/bin/python scripts/voxcpm-fixtures.py --model DIR --wav clip.wav \\
        --transcript "What the clip says." --out /tmp/voxcpm-fx
    KVAD_VOICE_FIXTURES=/tmp/voxcpm-fx cargo test --release -p kvad-gpu voice::tests -- --ignored --nocapture

DIR is the checkpoint's directory in the Hub cache. `--no-deps` leaves out
the packages that only training and the demo page want. The reference reads
`audiovae.pth` with `weights_only=True`, which runs none of the pickle.
"""
import argparse
import json
import os

import torch

if not hasattr(torch.jit, "script"):
    # Gone in torch 2.16; the reference uses it only to go faster.
    torch.jit.script = lambda f: f
import librosa
from safetensors.torch import save_file
from voxcpm.model import voxcpm2
from voxcpm.model.voxcpm2 import VoxCPM2Model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--transcript", required=True)
    ap.add_argument("--design", default="(A gruff middle-aged woman, a shipwright)Båten er ikke ferdig, Åsa.")
    ap.add_argument("--clone", default="Kom tilbake når øksa er skarp.")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--max-len", type=int, default=12)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # torch 2.16's oneDNN refuses the audio VAE's grouped convolutions on ARM
    # ("illegal immediate parameter"); torch's own take them.
    torch.backends.mkldnn.enabled = False
    voxcpm2.pick_runtime_dtype = lambda device, dtype: "float32"
    model = VoxCPM2Model.from_local(args.model, optimize=False, device="cpu")
    out = {}

    wave, _ = librosa.load(args.wav, sr=16000, mono=True)
    out["audio16"] = torch.from_numpy(wave)
    out["clip"] = torch.stack([model._encode_wav(args.wav, padding_mode=side) for side in ("right", "left")])

    # The stages, as the reference's own loop calls them.
    seen = {}
    keep = lambda name, t: seen.setdefault(name, []).append(t.detach().float().clone())
    lm, residual, solve, stop = model.base_lm.forward, model.residual_lm.forward, model.feat_decoder.solve_euler, model.stop_head.forward

    def lm_(*a, **k):
        r = lm(*a, **k)
        keep("lm", r[0][0])
        return r

    def residual_(*a, **k):
        r = residual(*a, **k)
        keep("residual", r[0][0])
        return r

    def solve_(x, t_span, mu, cond, **k):
        r = solve(x, t_span, mu, cond, **k)
        for name, t in (("noise", x), ("mu", mu), ("cond", cond), ("latent", r)):
            keep(name, t)
        return r

    def stop_(x):
        r = stop(x)
        keep("stop", r)
        return r

    model.base_lm.forward, model.residual_lm.forward = lm_, residual_
    model.feat_decoder.solve_euler, model.stop_head.forward = solve_, stop_

    meta = {"steps": args.steps, "cfg": 2.0, "transcript": args.transcript, "design": {"text": args.design}, "clone": {"text": args.clone}}
    clip = model.build_prompt_cache(prompt_text=args.transcript, prompt_wav_path=args.wav, reference_wav_path=args.wav)
    for name, text, cache in (("design", args.design, None), ("clone", args.clone, clip)):
        seen.clear()
        torch.manual_seed(1)
        wav, _, _ = model.generate_with_prompt_cache(
            target_text=text, prompt_cache=cache, inference_timesteps=args.steps, cfg_value=2.0, max_len=args.max_len
        )
        for k, v in seen.items():
            out[f"{name}.{k}"] = torch.cat(v, dim=0).contiguous()
        out[f"{name}.wave"] = wav[0].contiguous()
        meta[name]["tokens"] = model.text_tokenizer((args.transcript if cache else "") + text)
        print(name, {k: list(v.shape) for k, v in out.items() if k.startswith(name)})

    # Flat: kvad's own reader of these files takes at most two axes.
    save_file({k: v.float().flatten() for k, v in out.items()}, os.path.join(args.out, "voxcpm.safetensors"))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
