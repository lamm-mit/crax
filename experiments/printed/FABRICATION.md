# Fabrication and test record of the printed specimens

The record behind SI Section S18.1 (Tables S31 and S32, Fig. S17). Machine settings of the slicer are in
`print_settings.json`; specimen geometry and the build plates are made by `01_build_plates.py` (`specimens.py`).

## Specimens

| Item | Record |
|---|---|
| Geometry | ASTM D638-14 Type I dogbone: 165.0 x 19.0 mm overall, narrow section 57.0 x 13.0 mm, fillet radius 76.0 mm, thickness 3.2 mm; gross gauge section A0 = 41.6 mm^2; 25.0 mm clamp zone per end, printed solid |
| Lattice | fills the gauge and both tapers; cell 4.333 mm (13/3 mm, three cells across the gauge; regular hexagon 4.333 x 7.50 mm), rotated by the raster angle L inside the fixed outline; floating islands removed |
| Cells | binary 100 x 100 cells (hexagon 100 x 173) from `designs/<key>/`; support-rule binarization, CRAX-MWΩ at the 0.5 level set of its final physical density |
| Working mask | 30 um pixels (144.4 px per cell), linear resampling, periodic tiling, rotation, threshold 0.5 |
| Tab relief slots | lattice dogbones only: three slots per tab along the load, 3.0 x 15.9 mm, 3.1-19.0 mm from the tab end |
| Print simulation | vertical build, bottom-up: unsupported wall stubs removed (0.05-0.93 % of the solid); the plate end with fewer removed pixels kept |
| Mesh | 0.5-level contours extruded to 3.2 mm; watertight |
| Identifiers | engraved 0.3 mm deep (strokes 0.30 mm): `<code> <L> D<replicate>` on both faces of both tabs (vertical plate), `solid 000 F<n>` on the top face (flat plate). Codes: WQ = CRAX-WΩ, WU = CRAX-WU, M3W = CRAX-MWΩ, hc = squashed honeycomb, hex = regular hexagon, rb = running bond, solid = solid dogbone |
| Designed gauge solid fraction | central 50 mm of the final print mask: 0.340-0.360 (lattices), 0.384 (running bond), 1 (solid); `results/gauge_solid_fraction.csv` (step 2). The specimens were not weighed |

## Printing

| Item | Record |
|---|---|
| Printer | Elegoo Saturn 4 Ultra, masked stereolithography (MSLA); 11520 x 5120 px LCD on 218.88 x 122.88 mm; 19 um pixel along the long bed axis (specimen thickness on the vertical plate), 24 um along the short bed axis (specimen width) |
| Resin | Elegoo 8K Standard, Space Grey; listed density 1.195 g/cm^3 (used for all specific values); vendor-listed tensile strength 44.7 MPa (measured 47.6 MPa, vertical solids); 405 nm light source; lot not recorded |
| Vertical plate | 78 dogbones standing on end (load axis = build direction) in four rows, plus three z-overcure gauge coupons (print-accuracy checks); 0.05 mm layers, 3300 per dogbone |
| Flat plate | four solid dogbones lying on their faces (load axis in the layer planes; thickness along the build direction, 64 layers); separate plate, same print settings |
| Supports, vertical | 12 pillars per dogbone (2 x 6; 1.5 mm diameter, 3.0 mm tall, 1.0 mm cones to 0.9 mm tips) on the lower tab end, on 1.2 mm raft islands of at most seven items (45-degree lead-in, rounded corners); 5.2 mm support stack = 104 layers |
| Supports, flat | 170 pillars per dogbone under the whole lower face (0.7 mm tips, <= 4.5 mm spacing, >= 1 mm from every edge), one raft per specimen, same 5.2 mm stack |
| Slicer | Elegoo SatelLite 4.2.2.29, profile "Normal"; projects `tray_10_dogbone` (vertical) and `solid_dogbones_flat` (flat); `print_settings.json` |
| Exposure | normal layers 3.33 s with 0.5 s rest after each exposure; bottom layers at 25 s (first layer 35 s): 104 on the vertical plate (the whole support stack), 100 on the flat plate; 6 transition layers; anti-aliasing, image blur and size compensation off; vat heater off |
| Post-processing | isopropyl alcohol in an Elegoo Mercury Plus V3.0 wash station, 3 min in used and then 3 min in clean alcohol; dried for several hours under a fan in a climate-controlled room (about 21 C); UV post-cure 15 min in the same unit; supports clipped and their nubs sanded flat (flat solids: supports on one face, clipped and sanded flat) |
| Date | printed and post-cured on 1 October 2026 |

## Testing

| Item | Record |
|---|---|
| Frame | Instron 68TM universal testing system (6800 series), Bluehill Universal 4.55 |
| Load cells | 5 kN biaxial load cell on 8 October 2026 (test day 1); 10 kN axial load cell on 9 October 2026 (test day 2). The test-day term of the statistics absorbs any difference between the cells together with day-to-day differences |
| Grips | manual screw-action (vise) grips; nominal grip separation 115.0 mm; the solids were clamped 5-14 mm deeper than the lattices (crosshead start position in `results/statistics.json`, `vertical_vs_flat`) |
| Strain | Instron Advanced Video Extensometer; frames saved for 57 of the 77 tests (none in the first session, 8 October, 20 tests); gauge strain from two windows 50 mm apart in the straight section (steps 4-5) |
| Control and acquisition | 1 N preload, then crosshead displacement at 5 mm/min (measured 4.999-5.000 mm/min); data at 50 Hz and at every 12.5 N change of force; end when the force had fallen to 5 % of its peak |
| Test days | 8 October 2026: 27 tests; 9 October 2026: 50 tests, including every solid; climate-controlled room at about 21 C (70 F), humidity not recorded |
| Specimens | 82 planned (78 vertical dogbones, 4 flat solids); 77 tested (76 enter the work statistics), 5 not tested (Table S32; `data/printed/tests.csv`) |
