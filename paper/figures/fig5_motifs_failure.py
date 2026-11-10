#!/usr/bin/env python3
"""Fig. 5, motif classes without a template, and how the designs fail (main text; the former Figs. 5 and 6, merged
2026-11-09):
  a  key: every cell the figure plots as a 2 x 2 tile above its coloured name or marker (CRAX designs, SIMP baselines,
     canonical cells; one example of each random family; glass sponge, hierarchical, triangulated; the eight other
     CRAX designs of the SI as a 3 x 3 grid of single cells)
  b  the three main-text CRAX designs beside their nearest random structure; DINOv2 image embedding (PCA)
  c  cell topology: topological disorder mu2 against pore-size polydispersity
  d  final damage of 4 x 4 periodic supercells, load along x and along y (realization 0)
  e  dominant-row damage share against the SENT toughness swing (SIMP-KU, swing infinite, omitted)
  f  toughness swing against the wall-normal coverage gap (marker = point-symmetry class)
  g  mean crack deflection |theta| against the fabric anisotropy A, virtual compact tension and printed specimens
Panels a-c are drawn by fig5_motifs.py (b printed at 95 %), d-g by fig6_mechanisms.py; the panels not shown here are
in SI Figs. S11 (si_fig11_mechanisms.py) and S17 (si_fig17_motifs.py).

Data:
  a-c  analysis/morphology/results/ (library.csv / library.npz, descriptors.csv, descriptor_classes.csv,
       descriptor_fingerprints.csv, motif_distance_table.csv, motif_distance_summary.json) and
       data/morphology/embeddings.npz, read and checked through morphology.py
  d    data/scale_transfer/supercell_4x4_damage/ ({design}_deg000_history.npz: last stored frame; {design}_deg090_
       field0_final.npz + _history.npz for the cell)
  e    data/cracked_specimens/sent_crack_geometry.json ("deloc": row_share), data/cracked_specimens/sent_rows.csv
  f    designs/<key>/design.npy (wall-normal coverage gap computed here), data/cracked_specimens/sent_rows.csv
  g    data/cracked_specimens/compact_tension_crack_paths.csv, compact_tension_crack_paths_by_design.csv,
       data/printed/crack_paths.csv

Output: out/fig5_motifs_failure.pdf / .png (17.8 cm wide); numbers in out/fig5_motifs_failure_numbers.json and
out/fig5_motifs_failure_claims.csv.
"""
import fig5_motifs as F5
import fig6_mechanisms as F6
import morphology as M
import style as st

NAME = "fig5_motifs_failure"


def main():
    st.apply()
    meta, ids, E, desc, lib = M.load()
    emb = M.embedding_numbers(meta, ids, E)
    cols = M.morpho_numbers(meta, ids, desc)
    pa = F5.panel_key(NAME, meta, ids, E, lib)
    pb = F5.panel_nearest_pca(NAME, meta, ids, E, emb, lib)
    pc = F5.panel_topology(NAME, meta, ids, cols)
    st.apply(F6.RC)
    pd_ = F6.panel_supercell_ends(NAME)
    pe = F6.panel_spread_swing(NAME)
    pf = F6.panel_isotropy(NAME)
    pg = F6.panel_theta_vs_A(NAME)
    rho = F6.NUM["spread_swing"]["spearman_row_share_vs_kq_swing"]
    print(f"e: Spearman rho = {rho['rho']:.2f} (n = {rho['n']}, omitted {rho['omitted']})")

    sz = lambda p: tuple(v * 72 for v in st.pdf_size_in(p))       # pt
    W = st.FULL_W * 72
    KH = sz(pa)[1]
    DY = KH + 6                                                   # b-g below the key
    y0, y1 = 154.0, 358.0                                         # tops of rows d/e and f/g (below DY)
    xc = W - sz(pc)[0] - 2
    xe = W - sz(pe)[0] - 2
    xg = W - sz(pg)[0] - 2
    items = [(pa, 0, 2, None, 1.0),
             (pb, 8, 2 + DY, None, 0.95),
             (pc, xc, 2 + DY, None, 1.0),
             (pd_, 0, y0 + DY, None, 1.0),
             (pe, xe, y0 + 4 + DY, None, 1.0),
             (pf, 0, y1 + DY, None, 1.0),
             (pg, xg, y1 + DY, None, 1.0)]
    letters = [("a", 0, 10), ("b", 0, 10 + DY), ("c", xc - 4, 10 + DY), ("d", 0, y0 + 8 + DY),
               ("e", xe, y0 + 8 + DY), ("f", 0, y1 + 8 + DY), ("g", xg, y1 + 8 + DY)]
    H = y1 + max(sz(pf)[1], sz(pg)[1]) + 2 + DY
    F5.compose_pt(NAME, items, (W, H), letters)
    F5.check_claims(("pca_dino", "emb_CRAX", "clip_CRAX", "example_"))
    F5.write_claims(NAME)
    st.write_numbers(NAME, F6.NUM)


if __name__ == "__main__":
    main()
