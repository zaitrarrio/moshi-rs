//! Hybrid split: CPU SEANet latent through the tail/head must
//! reproduce the unsplit codec exactly (this is the boundary the
//! GPU SEANet in moshi-backend-cuda plugs into).
use moshi_audio::FRAME_SAMPLES;
use moshi_mimi::{Mimi, MimiConfig};

fn signal(frames: usize) -> Vec<f32> {
    (0..frames * FRAME_SAMPLES)
        .map(|i| {
            let t = i as f32 / 24_000.0;
            0.3 * (2.0 * std::f32::consts::PI * 330.0 * t).sin()
                + 0.1 * (2.0 * std::f32::consts::PI * 990.0 * t).sin()
        })
        .collect()
}

#[test]
fn hybrid_boundary_matches_unsplit_exactly() {
    let cfg = MimiConfig::tiny();
    let pcm = signal(6);

    // Reference: unsplit split halves.
    let (mut enc, mut dec) = Mimi::synthetic(cfg.clone(), 7).split();
    let want_tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| enc.encode_frame(f))
        .collect();
    let want_pcm: Vec<Vec<f32>> = want_tokens.iter().map(|t| dec.decode_frame(t)).collect();

    // Hybrid: SEANet on the "external" side (here the CPU SEANet
    // via encode_seanet_frame on a second instance), tail/head CPU.
    let (mut enc2, mut dec2) = Mimi::synthetic(cfg.clone(), 7).split();
    let (enc_weights, mut tail) = {
        // Export from a third instance so enc2 keeps its SEANet.
        let (e3, _d3) = Mimi::synthetic(cfg.clone(), 7).split();
        e3.into_hybrid()
    };
    let (dec_weights, mut head) = {
        let (_e3, d3) = Mimi::synthetic(cfg.clone(), 7).split();
        d3.into_hybrid()
    };
    // Export shapes: init 1->4, 4 stages, final -> dimension.
    assert_eq!((enc_weights.init.in_c, enc_weights.init.out_c), (1, 4));
    assert_eq!(enc_weights.stages.len(), 4);
    assert_eq!(enc_weights.final_conv.out_c, cfg.dimension);
    assert_eq!(dec_weights.init.in_c, cfg.dimension);
    assert_eq!(dec_weights.stages.len(), 4);
    assert_eq!(dec_weights.final_conv.out_c, 1);
    for (up, _res) in &dec_weights.stages {
        assert_eq!(up.weight_t.len(), up.kernel * up.out_c * up.in_c);
        assert_eq!(up.bias.len(), up.out_c);
    }

    let got_tokens: Vec<Vec<u32>> = pcm
        .chunks(FRAME_SAMPLES)
        .map(|f| {
            let latent = enc2.encode_seanet_frame(f);
            assert_eq!(latent.len(), cfg.dimension * cfg.latent_steps_per_frame());
            tail.encode_seanet_latent(&latent)
        })
        .collect();
    assert_eq!(got_tokens, want_tokens, "encode tokens must match exactly");

    let got_pcm: Vec<Vec<f32>> = got_tokens
        .iter()
        .map(|t| {
            let latent = head.decode_to_seanet_latent(t);
            dec2.decode_seanet_frame(&latent)
        })
        .collect();
    assert_eq!(got_pcm, want_pcm, "decode PCM must match exactly");
}
