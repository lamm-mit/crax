# Preparation script of the blind rating, run on 2026-10-03 (20:46:52 UTC) as a Bash here-document in the folder
# of the development-code study (make_library.py, library.csv and library.npz there correspond to 01_build_library.py
# and results/library.* here, with the internal labels translated by ../public_ids.json). Copied verbatim from the
# session transcript, except two absolute paths replaced by placeholders: the Python interpreter ('python') and the
# session-specific temporary folder ('<scratch>'). It drew the 20 random structures with random.Random(20261003)
# from structures 8-39 of each family, shuffled the 36 items per rater with random.Random(1000 + r), rendered each at
# 448 px (2 x 2 cells, dark = solid) to <scratch>/blind_v2/r{1,2,3}/img_XX.png and wrote the key
# (unblinding_key.json in this folder). `06_blind_raters.py prepare` re-creates the same images and key.
python - <<'EOF'
import csv, json, os, random, shutil
import numpy as np
import importlib.util
spec = importlib.util.spec_from_file_location("ml", "make_library.py"); ml = importlib.util.module_from_spec(spec); spec.loader.exec_module(ml)
meta = {r["id"]: r for r in csv.DictReader(open("library.csv"))}
lib = np.load("library.npz")
crax = ["mload2b_bin_support", "v7b_bin_support", "v6c_bin_support", "wqc_bin_support", "wuc_bin_support", "m3w_bin_support", "m4p_bin_support"]
simp = ["isostiff_binsup", "slab_nolv_binsup"]
motifs = ["rb_binsup", "hc_binsup", "hex_binsup", "voronoi_binsup", "glass_sponge", "hierarchical", "triangulated"]
rng = random.Random(20261003)
nulls = []
want = {"voronoi_ladder": 4, "bimodal_foam": 4, "labyrinth": 3, "stretched_lab": 3, "brick_jitter": 3, "mikado": 3}
for fam, k in want.items():
    pool = [i for i, m in meta.items() if m["family"] == fam and int(i.rsplit("_", 1)[1]) >= 8]   # not the 8 shown to Qwen; independent draws
    if fam == "voronoi_ladder":   # spread over the Lloyd ladder
        by = {}
        for i in pool: by.setdefault(json.loads(meta[i]["params"])["lloyd"], []).append(i)
        picks = [rng.choice(by[l]) for l in (0, 2, 8, 32) if l in by][:k]
    else:
        picks = rng.sample(pool, k)
    nulls += picks
items = crax + simp + motifs + nulls
print(len(items), "images")
SP = "<scratch>/blind_v2"
if os.path.exists(SP): shutil.rmtree(SP)
key = {}
for r in (1, 2, 3):
    d = f"{SP}/r{r}"; os.makedirs(d)
    order = items[:]; random.Random(1000 + r).shuffle(order)
    key[f"r{r}"] = {}
    for n, i in enumerate(order, start=1):
        ml.render(lib[f"img__{i}"], 448).save(f"{d}/img_{n:02d}.png"); key[f"r{r}"][f"img_{n:02d}"] = i
json.dump(dict(items=items, key=key, groups={i: (meta[i]["group"], meta[i]["sub"], meta[i]["family"], meta[i]["name"]) for i in items}), open("blind_v2_key.json", "w"), indent=1)
print("rater folders:", os.listdir(SP), len(os.listdir(SP + "/r1")))
EOF
