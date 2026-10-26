# Anonymization script of the single-rater naming round, run on 2026-08-26 (15:10:57 UTC). Copied verbatim from the
# session transcript, except the session-specific temporary folder replaced by '<scratch>'. It copied the 12 renders
# (224 px, 2 x 2 cells, dark = solid; embed_pngs/<label>.png, since deleted) to sample_01..12 in the order of
# random.Random(20260826).shuffle(sorted(labels)). The labels are internal labels of the development code
# (../public_ids.json). The key it wrote (blind_key.json) was lost; unblinding_key_reconstructed.json re-runs the shuffle.
cd <scratch> && python3 - <<'PY'
import json, os, random, shutil
KEY = {"hex_binsup": "regular hexagon", "hc_binsup": "squashed honeycomb",
       "rb_binsup": "running-bond", "voronoi_binsup": "voronoi",
       "glass_sponge": "glass sponge", "triangulated": "triangulated",
       "hierarchical": "hierarchical",
       "slab_nolv_binsup": "SIMP-KU", "isostiff_binsup": "SIMP-KΩ",
       "v6c_bin_support": "CRAX-WU-LV", "v7b_bin_support": "CRAX-WU",
       "mload2b_bin_support": "CRAX-WΩ"}
labs = sorted(KEY)
rng = random.Random(20260826)
rng.shuffle(labs)
os.makedirs("blind_pngs", exist_ok=True)
key = {}
for i, lab in enumerate(labs, 1):
    dst = f"blind_pngs/sample_{i:02d}.png"
    shutil.copy(f"embed_pngs/{lab}.png", dst)
    key[f"sample_{i:02d}"] = {"label": lab, "name": KEY[lab]}
json.dump(key, open("blind_key.json", "w"), indent=1)
print("blind set:", ", ".join(f"{k}<-{v['name']}" for k, v in key.items()))
PY
