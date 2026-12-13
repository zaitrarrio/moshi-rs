//! Offline verification of loader expectations against the real
//! checkpoint header, captured as a fixture (names/shapes only, no
//! weights). Source: kyutai/moshika-candle-q8
//! `tokenizer-e351c8d8-checkpoint125.safetensors`
//! (384,644,900 bytes, sha256
//! 09b782f0629851a271227fb9d36db65c041790365f11bbe5d3d59369cf863f50).

use std::collections::HashMap;

use moshi_mimi::{expected_tensors, MimiConfig};

fn fixture() -> HashMap<String, (String, Vec<usize>)> {
    let text = include_str!("fixtures/tokenizer-manifest.json");
    let v: serde_json::Value = serde_json::from_str(text).unwrap();
    assert_eq!(v["file"], "tokenizer-e351c8d8-checkpoint125.safetensors");
    assert_eq!(v["size_bytes"], 384_644_900);
    assert_eq!(v["tensor_count"], 318);
    v["tensors"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| {
            (
                t["name"].as_str().unwrap().to_string(),
                (
                    t["dtype"].as_str().unwrap().to_string(),
                    t["shape"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|s| s.as_u64().unwrap() as usize)
                        .collect(),
                ),
            )
        })
        .collect()
}

#[test]
fn loader_expectations_match_real_header() {
    let fixture = fixture();
    assert_eq!(fixture.len(), 318);
    assert!(fixture.values().all(|(dtype, _)| dtype == "F32"));

    // 8-codebook config: every required tensor exists in the real
    // checkpoint with exactly the expected shape.
    let expected = expected_tensors(&MimiConfig::v0_1(8));
    assert_eq!(expected.len(), 246);
    for (name, shape) in &expected {
        let (_, got) = fixture
            .get(name)
            .unwrap_or_else(|| panic!("required tensor {name} absent from checkpoint"));
        assert_eq!(got, shape, "shape mismatch for {name}");
    }

    // The 72 tensors not loaded are exactly acoustic codebooks
    // 8..32 (rvq_rest layers 7..31, 3 tensors each).
    let required: std::collections::HashSet<&str> =
        expected.iter().map(|(n, _)| n.as_str()).collect();
    let extra: Vec<&String> = fixture
        .keys()
        .filter(|n| !required.contains(n.as_str()))
        .collect();
    assert_eq!(extra.len(), 72);
    for name in extra {
        assert!(
            name.starts_with("quantizer.rvq_rest.vq.layers."),
            "unexpected extra tensor {name}"
        );
        let layer: usize = name
            .trim_start_matches("quantizer.rvq_rest.vq.layers.")
            .split('.')
            .next()
            .unwrap()
            .parse()
            .unwrap();
        assert!((7..31).contains(&layer), "{name}");
    }

    // 32-codebook config requires the whole checkpoint, no more.
    let expected32 = expected_tensors(&MimiConfig::v0_1(32));
    assert_eq!(expected32.len(), 318);
    for (name, shape) in &expected32 {
        assert_eq!(&fixture[name].1, shape, "{name}");
    }
}
