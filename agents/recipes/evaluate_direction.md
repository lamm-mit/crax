# Recipe: evaluate a design along one direction

**Goal.** Absorbed work and peak stress of one design under uniaxial strain along one direction, with their spread over
disorder realizations.

**Use when** you need the response of a known design in one direction, or the stress–strain curves behind a number. To
compare designs, use [certify_against_canonical.md](certify_against_canonical.md); for direction dependence, use
[rose_and_direction_dependence.md](rose_and_direction_dependence.md).

## Steps

1. **Pick the design.** A paper design by name (`{"name": "crax_wu"}`) or your own design folder
   (`{"path": "runs/my_opt/design"}`). Note how it was binarized; the certification protocol applies the support rule.
2. **Pick the direction** in degrees from the cell $x$ axis, in $[0, 180)$. The uniaxial designs were optimized at
   $0°$.
3. **Write the input.** Use the certification protocol and held-out realizations unless you have a reason not to:

   ```json
   {
     "command": "simulate",
     "design": {"name": "crax_wu"},
     "model": {"phase_field_length": 0.025},
     "realizations": {"set": "certification_uniaxial", "samples": [0, 1]},
     "protocol": {"name": "certification"},
     "loading": {"type": "uniaxial_strain", "direction_deg": 0},
     "output": {"history": true}
   }
   ```

   `samples` takes samples 0 and 1 of each of the three seeds, 6 of the 48 held-out realizations (about 35
   GPU-minutes). Drop it for the full set.
4. **Run** `crax simulate input.json --output result.json`.
5. **Check before reading numbers:** `status` is `ok`; `derived.phase_field_length` is the value you intended;
   `derived.phase_field_length_over_h` is at least 2.5; `warnings` is empty or understood; every realization's history
   has passed its peak before the end of the strain window (if not, the work is truncated by the window).

## Reading the output

- `summary.specific_work.mean`, `.cvar50` (mean of the worse half) and `.ci95` per unit solid volume, in code stress
  units $S$.
- `summary.specific_peak_stress`: cell strength per unit solid volume.
- `realizations[].history`: macroscopic stress against applied strain; the area under it to 2 % strain is `work`.
- With a subset of `samples`, `comparable_to_paper` is false: the numbers are fine for exploration, but quote the full set for
  anything you report.

## Pitfalls

- A number from one direction says nothing about other directions; anisotropic cells (CRAX-WU, running bond) can lose
  most of their work off-axis.
- Work is a single-cell design proxy, not a toughness ([../AGENTS.md §6](../AGENTS.md#6-what-the-results-mean-and-what-they-do-not)).
- If you change the material, recompute $\ell_{ch}/L$ (reported in `derived`) and check that $f_0/E_0$ is well inside the
  2 % window.
