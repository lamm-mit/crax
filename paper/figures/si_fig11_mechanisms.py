#!/usr/bin/env python3
"""SI Fig. S11, failure mechanisms: the panels not shown in main-text Fig. 5.
  a  4 x 4 periodic supercells, load along x: specific stress per cell of realization 0 with the peak and half-load
     frames, the damage at these frames, and the final damage of realizations 1 and 2 (the end of realization 0
     along x and the end along y are main-text Fig. 5d)
  b  the same work by two routes: single cell, CRAX-WU-LV against running bond, four realizations each
  c  crack deflection in virtual compact-tension specimens against the load direction (two straight, two
     deflecting designs; dashed: the fabric direction)
Panels drawn by fig6_mechanisms.py.

Data:
  a  data/scale_transfer/supercell_4x4_damage/ ({design}_deg000_history.npz, {design}_deg000_field{1,2}_final.npz)
  b  data/scale_transfer/single_cell_curves.npz, data/scale_transfer/supercell_rows.csv (evaluation run
     supercell_small)
  c  data/cracked_specimens/compact_tension_crack_paths_by_design.csv, compact_tension_crack_paths_summary.json

Output: out/si_fig11_mechanisms.pdf / .png (17.8 cm wide); numbers in out/si_fig11_mechanisms_numbers.json.
"""
import fig5_motifs as F5
import fig6_mechanisms as F6
import style as st

NAME = "si_fig11_mechanisms"


def main():
    st.apply(F6.RC)
    pa = F6.panel_supercell_si(NAME)
    pb = F6.panel_two_routes(NAME)
    pc = F6.panel_ct_deflection(NAME)
    W = st.FULL_W * 72
    HA = st.pdf_size_in(pa)[1] * 72
    dB = HA + 4 - 213                                             # rows b, c below a
    items = [(pa, 0, 2, None, 1.0),
             (pb, 0, 221.44 + dB, None, 1.0),
             (pc, 200, 236.2 + dB, None, 1.0)]
    letters = [("a", 0, 9), ("b", 0, 228 + dB), ("c", 196, 228 + dB)]
    F5.compose_pt(NAME, items, (W, 380 + dB), letters)
    st.write_numbers(NAME, F6.NUM)


if __name__ == "__main__":
    main()
