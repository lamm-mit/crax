# Provenance of the blind-rating and naming data

This folder holds the records of the two rating rounds with large-language-model raters that the paper uses:

| Folder | Round | Used in the paper |
|---|---|---|
| `blind_raters/` | Three independent blind raters, 3 October 2026, 36 images each (7 CRAX designs, 2 SIMP baselines, 7 motifs, 20 random structures) | SI "Blind raters" (prompt quoted, Fleiss kappa, rater table); main-text Fig. 5c |
| `single_rater_naming/` | One rater, 26 August 2026, 12 images (3 main-text designs, 2 SIMP baselines, 7 motifs), no random structures | SI "Joint image-text space" and its figure (corroboration only; not used by Fig. 5) |

Every rater was a fresh Claude Code subagent (Anthropic; agent type `general-purpose`, model parameter `fable`) started
with no project context. The model identifiers recorded in the session transcripts are `claude-fable-5-1` (3 October)
and `claude-fable-5` (26 August). The transcripts show that each rater opened its own images one at a time with the
Read tool (36 or 12 reads) and made no other tool call. The prompts, answers and preparation scripts were copied from the
session transcripts on 9 October 2026; the transcripts themselves were only read and are not published.

## Files

Status: **verbatim** = copied unchanged; **verbatim, path removed** = unchanged except an absolute local path replaced by
a placeholder; **reconstructed** = derived after the fact (how is stated in the file); **summary** = written for this
release from the transcripts.

| File | Status | What it is |
|---|---|---|
| `public_ids.json` | summary | Translation of the internal labels that appear in the verbatim records (see below) to the public identifiers of `results/library.csv` |
| `blind_raters/rater{1,2,3}_prompt.txt` | verbatim, path removed | The prompt of each rater. The three prompts differed only in the image folder; its absolute path (a temporary, session-specific folder) is replaced by `[folder]`, as in the SI quotation, which makes the three files identical |
| `blind_raters/rater{1,2,3}_answer.md` | verbatim | Each rater's final answer: a Markdown table with one row per image (img, name, bio, origin, conf, cue). Parsed by `../06_blind_raters.py` |
| `blind_raters/unblinding_key.json` | verbatim | The key written by the preparation script before the raters were started and opened only after all three answers were in: the 36 items, rater r's image order (`img_01`..`img_36` -> item) and each item's group, family and working name |
| `blind_raters/prepare_images_original.sh` | verbatim, paths removed | The command that selected the 36 items, drew the 20 random structures with `random.Random(20261003)` from structures 8-39 of each family (never shown to the vision-language model), shuffled each rater's order with `random.Random(1000 + r)`, rendered the 448 px images and wrote the key. Two absolute paths (Python interpreter, temporary folder) are replaced by `python` and `<scratch>`; the comment block at the top was added for this release |
| `blind_raters/session_metadata.json` | summary | Per rater: task description, agent type, recorded model identifier, launch and finish times, number of image reads, folders read |
| `single_rater_naming/prompt.txt` | verbatim, path removed | The prompt; the absolute path of the first image is replaced by `[folder]/sample_01.png`. The SI quotation additionally joins the lines of the closing answer template |
| `single_rater_naming/answer.txt` | verbatim | The rater's final answer: twelve blocks `sample_NN` / `MOTIF` / `CLASS` / `BIO` |
| `single_rater_naming/prepare_images_original.sh` | verbatim, path removed | The command that copied the 12 renders to `sample_01..12` in the order of `random.Random(20260826).shuffle(sorted(labels))`; the temporary folder is replaced by `<scratch>`, and the comment block at the top was added |
| `single_rater_naming/unblinding_key_reconstructed.json` | reconstructed | The sample -> structure key, obtained by re-running the seeded shuffle of the preparation command (the original key file was deleted with the temporary folder). It agrees with the owners of the phrases in `joint_space_original.json` for all 12 structures |
| `single_rater_naming/descriptions_reconstructed.json` | reconstructed | `answer.txt` in structured form (motif, class, biological analogue per structure, text verbatim), assigned with the reconstructed key; the input of `../08_joint_space.py` |
| `single_rater_naming/joint_space_original.json` | stored result | The result of the original joint-space computation (26 August 2026): the phrase nearest each image (the readout of the SI figure; 7 of 12 images nearest their own description) and a 3D layout not used by any paper figure. Structure names translated to public identifiers; otherwise unchanged |
| `single_rater_naming/session_metadata.json` | summary | As for the blind raters |

## Internal labels inside the verbatim records

The records were written with the working labels of the development code, and they are left as written so that they
stay verbatim. `public_ids.json` translates them, e.g. `mload2b_bin_support` = CRAX-WΩ (`crax_womega`),
`v7b_bin_support` = CRAX-WU, `v6c_bin_support` = CRAX-WU-LV, `wqc_bin_support` / `wuc_bin_support` = CRAX-WΩ / CRAX-WU
re-optimized at the certification discretization, `m3w_bin_support` = CRAX-MWΩ, `m4p_bin_support` = CRAX-MPΩ_0.6,
`isostiff_binsup` = SIMP-KΩ, `slab_nolv_binsup` = SIMP-KU, `rb_binsup` / `hc_binsup` / `hex_binsup` / `voronoi_binsup` =
running bond / squashed honeycomb / regular hexagon / Voronoi foam. Random structures keep their index and change only
the family label (`voronoi_ladder` -> `lloyd_voronoi`, `stretched_lab` -> `stretched_labyrinth`, `brick_jitter` ->
`jittered_running_bond`, `mikado` -> `strut_network`; `bimodal_foam` and `labyrinth` are unchanged). The working names in
the key (for example "WΩ-conv", "M3W (macro)", "SIMP-KU (slab)") and the folder names in the preparation commands
(`blind_v2`, `blind_pngs`, `embed_pngs`) are working names of the same kind. The analysis scripts read the verbatim
key and translate it with `public_ids.json`.

## What is not available

- **The image files shown to the raters** were written to temporary folders that no longer exist. The 3 October images
  are exactly re-creatable: `python analysis/morphology/06_blind_raters.py prepare` re-creates them from the library with
  the same seeds and confirms that its key equals `unblinding_key.json` item by item and image by image. The 26 August
  renders followed the same 224 px render convention (`study.render`), but their byte identity cannot be checked.
- **The original key of the 26 August round** is lost; `unblinding_key_reconstructed.json` replaces it (see above).
- **The intermediate vectors of the joint-space computation** are lost; `joint_space_original.json` keeps its result.
  Re-running `08_joint_space.py` with re-created renders and current library versions gives the same nearest phrase for
  11 of the 12 images; the regular hexagon then lies nearest the anchor word "regular honeycomb" instead of its own
  description, so the count of images nearest their own description is 6 instead of the stored 7.
- **A first naming round on 26 August** (different questions, same 12 images and rater setup) is not used in the paper
  and is not included.
