use super::*;
use kvad::speech::reference::gap;
use kvad::voice::Clip;

/// Against `scripts/voxcpm-fixtures.py`: the reference's f32 numbers stage by
/// stage, for a described voice and for a clip that is gone on from.
///
/// ```text
/// KVAD_VOICE_FIXTURES=/tmp/voxcpm-fx cargo test --release -p kvad-gpu voice::tests -- --ignored --nocapture
/// ```
///
/// `KVAD_VOICE_GPU=f32,bf16,f16,q8` picks the precisions; f32 by default.
/// Each step is given the reference's own patch and noise, so that a
/// difference is that step's and not the sum of those before it.
#[test]
#[ignore]
fn voxcpm_agrees_with_the_reference() {
    let dir = std::path::PathBuf::from(std::env::var("KVAD_VOICE_FIXTURES").expect("KVAD_VOICE_FIXTURES is not set"));
    let fx = kvad::weights::Checkpoint::open(&[dir.join("voxcpm.safetensors")]).unwrap();
    let meta = kvad::weights::read_json(&dir.join("meta.json")).unwrap();
    let files = Files::local(kvad::voice::DEFAULT_MODEL).expect("VoxCPM2 is not in the cache");
    let device = crate::model::pick_device(None).unwrap();
    let wanted = std::env::var("KVAD_VOICE_GPU").unwrap_or_else(|_| "f32".into());
    let mut failed = Vec::new();
    for name in wanted.split(',') {
        let (dtype, quant) = match crate::model::parse_dtype(name) {
            Some(dt) => (dt, None),
            None => (DType::F32, crate::model::parse_quant(name).flatten()),
        };
        eprintln!("--- {name}");
        let v = Voice::load(kvad::voice::DEFAULT_MODEL, &files, device.clone(), dtype, quant, &mut |m| eprintln!("{m}")).unwrap();
        // A load is admitted by the sizes of the files, headers and all.
        if dtype == DENSE || quant.is_some() {
            let (said, took) = (weight_bytes(&files, quant).unwrap() as f64, v.weight_bytes() as f64);
            eprintln!("weights: {said} expected, {took} loaded");
            assert!((said / took - 1.0).abs() < 0.03, "{name}: {said} bytes expected and {took} loaded");
        }
        // Of the largest number in the reference.
        let bound = if name == "f32" { 2e-3 } else { 0.25 };
        let mut check = |what: &str, ours: &Tensor, theirs: &[f32]| {
            let ours = ours.to_dtype(DType::F32).unwrap().flatten_all().unwrap().to_vec1::<f32>().unwrap();
            let (max, scale) = gap(&ours, theirs);
            eprintln!("{what:<18} max gap {max:.2e} of {scale:.2}");
            // Below f32 a patch is another patch, not a worse one: ten steps
            // of diffusion make a small difference in what they follow a
            // large one. That is judged by ear and by a Whisper
            // (docs/voice-plan.md), and only shown here.
            let shown_only = name != "f32" && what.ends_with("latent");
            if max > bound * scale && !shown_only {
                failed.push(format!("{name}: {what} is {max} from the reference's, whose largest is {scale}"));
            }
        };
        let theirs = |key: &str| fx.get(key).unwrap().data;
        let on = |key: &str, shape: &[usize]| Tensor::from_vec(theirs(key), shape, &device).unwrap();

        let audio = theirs("audio16");
        let (right, left) = (v.vae.encode(&audio, false).unwrap(), v.vae.encode(&audio, true).unwrap());
        check("clip", &Tensor::cat(&[&right, &left], 0).unwrap(), &theirs("clip"));

        for (case, transcript) in [("design", None), ("clone", meta["transcript"].as_str())] {
            let clip = transcript.map(|t| Clip { samples: audio.clone(), transcript: Some(t.into()) });
            let req = VoiceRequest { text: meta[case]["text"].as_str().unwrap().into(), clip, ..Default::default() }.resolved().unwrap();
            let ids: Vec<u32> = meta[case]["tokens"].as_array().unwrap().iter().map(|t| t.as_u64().unwrap() as u32).collect();
            assert_eq!(kvad::voice::encode(&v.tok, &format!("{}{}", transcript.unwrap_or(""), req.text)).unwrap(), ids, "{case}: the tokens");
            let prompt = Prompt::new(&v.tok, &req).unwrap();
            // The reference's own latents, so that a stage is judged alone.
            let n = fx.get("clip").unwrap().data.len() / 2 / (PATCH * LATENT);
            let clips = on("clip", &[2 * n, PATCH, LATENT]);
            let half = |i: usize| clips.narrow(0, i * n, n).unwrap().contiguous().unwrap();
            let (right, left) = (half(0), half(1));
            let (mut s, [_, residual]) = v.read(&prompt, req.clip.as_ref().map(|_| &right), req.clip.as_ref().map(|_| &left)).unwrap();
            let rows = residual.dim(0).unwrap();
            let theirs_all = theirs(&format!("{case}.residual"));
            check(&format!("{case} residual"), &residual, &theirs_all[..rows * LM.0]);

            let steps = theirs(&format!("{case}.latent")).len() / (PATCH * LATENT);
            // `[steps, 64, 4]` there, `[steps, 4, 64]` here.
            let patches = |key: &str| on(&format!("{case}.{key}"), &[steps, LATENT, PATCH]).transpose(1, 2).unwrap().contiguous().unwrap();
            let (noise, latent) = (patches("noise"), patches("latent"));
            let (mut drawn, mut stops) = (Vec::new(), Vec::new());
            for i in 0..steps {
                let at = |t: &Tensor| t.narrow(0, i, 1).unwrap().contiguous().unwrap();
                drawn.push(v.draw(&s, &at(&noise), 10, 2.0).unwrap());
                stops.push(v.stop(&s).unwrap());
                v.hear(&mut s, &at(&latent).to_dtype(v.dtype).unwrap()).unwrap();
            }
            check(&format!("{case} latent"), &Tensor::cat(&drawn, 0).unwrap(), &latent.flatten_all().unwrap().to_vec1::<f32>().unwrap());
            check(&format!("{case} stop"), &Tensor::cat(&stops, 0).unwrap(), &theirs(&format!("{case}.stop")));

            let (join, skip) = match transcript {
                Some(_) => (vec![left.narrow(0, n - n.min(JOIN), n.min(JOIN)).unwrap()], n.min(JOIN) * PATCH * vae::HOP),
                None => (vec![], 0),
            };
            let all: Vec<Tensor> = join.into_iter().chain([latent]).collect();
            let wave = v.vae.decode(&Tensor::cat(&all, 0).unwrap()).unwrap();
            check(&format!("{case} wave"), &Tensor::new(&wave[skip..], &Device::Cpu).unwrap(), &theirs(&format!("{case}.wave")));
        }
        drop(v);
        crate::common::settle(&device).unwrap();
    }
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

/// Of the ten steps, the first stands still and none goes backwards.
#[test]
fn the_schedule_runs_from_noise_to_sound() {
    let t = schedule(10);
    assert_eq!((t[0], t.len()), (1.0, 11));
    assert!(t[10].abs() < 1e-12 && t.windows(2).all(|w| w[0] > w[1]));
}
