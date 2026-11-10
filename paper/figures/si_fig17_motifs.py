#!/usr/bin/env python3
"""SI Fig. S17, motif study: the instruments and controls not shown in main-text Fig. 5.
  a  DINOv2 distance to the nearest canonical motif (1 = median spacing of the motifs): CRAX designs, motifs and the
     240 random structures, one strip per population
  b  strut-thickness fingerprint: CV of the strut thickness between struts, same populations
  c  blind raters (3 raters x 36 images): closest load-bearing biological structure and most likely origin, answer
     counts per population (shade = share of the row)
  d  answers of an open-weight vision-language model (Qwen2-VL-7B; majority of three option orders)
The example gallery and legend of the former Fig. 5 are the key of main-text Fig. 5a. Panels drawn by fig5_motifs.py
(c and d are the two halves of one table, placed as separate panels).

Data: analysis/morphology/results/ (library.csv, descriptors.csv, descriptor_classes.csv, descriptor_fingerprints.csv,
motif_distance_table.csv, motif_distance_summary.json, rater_answers.csv, rater_summary.json, vlm_table.csv) and
data/morphology/embeddings.npz, read and checked through morphology.py; nothing is re-embedded or re-rated.

Output: out/si_fig17_motifs.pdf / .png (17.8 cm wide); quoted numbers in out/si_fig17_motifs_claims.csv.
"""
import fig5_motifs as F5
import morphology as M
import style as st

NAME = "si_fig17_motifs"


def main():
    st.apply()
    meta, ids, E, desc, lib = M.load()
    emb = M.embedding_numbers(meta, ids, E)
    cols = M.morpho_numbers(meta, ids, desc)
    L, by = M.rater_numbers()
    pa = F5.panel_motif_distance(NAME, meta, ids, emb)
    pb = F5.panel_strut_thickness(NAME, meta, ids, cols)
    pc, ysplit, hc = F5.panel_raters(NAME, L, by)
    W = st.FULL_W * 72
    items = [(pa, 4, 2, None, 1.0),
             (pb, 244, 6, None, 1.0),
             (pc, 0, 179.52, (0, 0, W, ysplit), 1.0),                       # blind raters
             (pc, 0, 370 - (ysplit - 192.48), (0, ysplit, W, hc), 1.0)]     # vision-language model
    letters = [("a", 0, 10), ("b", 236, 10), ("c", 0, 186), ("d", 0, 382)]
    F5.compose_pt(NAME, items, (W, 476.0), letters)
    F5.check_claims(("panel_c_", "kappa", "qwen_grid", "emb_CRAX", "clip_CRAX"))
    F5.write_claims(NAME)


if __name__ == "__main__":
    main()
