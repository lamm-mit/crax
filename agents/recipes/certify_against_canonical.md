# Recipe: certify a design against the canonical cells

**Goal.** A defensible comparison of a design with reference cells: paired differences in specific work, its lower tail
and specific peak stress, with intervals and tests, under the paper's certification protocol.

## The certification protocol (fixed)

Binarize the design (support rule: solid where the physical density exceeds 0.01), project at $\beta = 1024$ on the
native grid, block-replicate to resolution 200, use the optimization floors and $`\ell = 0.025\,L`$ for every design, and
load to 2 % strain in 136 load steps × 6 staggered sweeps. Realizations: 48 held-out ones along the load direction
(uniaxial mode) or 16 at each of 12 directions (rose mode), the same for every square-cell design.
[../../docs/physics.md §13](../../docs/physics.md#13-certification-protocol-and-statistics) gives the details.

## Steps

1. **Choose the mode from how the design was optimized.** Uniaxially optimized cells: `"mode": "uniaxial"` along their
   optimization direction. Cells optimized over random directions: `"mode": "rose"`. Comparing a uniaxial design on the
   rose (or the reverse) answers a different question; label it as such.
2. **Choose references.** `{"preset": "paper_uniaxial"}` (or `"paper_rose"`) gives the paper's set in the order of its
   tables (running bond, squashed honeycomb, Voronoi foam, SIMP-KU-LV, SIMP-KU, SIMP-KΩ, regular hexagon), or list
   designs by name.
3. **Write the input** ([../examples/certify_uniaxial.json](../examples/certify_uniaxial.json)):

   ```json
   {
     "command": "certify",
     "design": {"path": "runs/my_opt/design"},
     "references": {"preset": "paper_uniaxial"},
     "mode": "uniaxial",
     "direction_deg": 0,
     "output": {"directory": "runs/certify_my_opt"}
   }
   ```

   Leave out `model` and `protocol` to get the paper's certification model and protocol. If your design was optimized
   with another material, pass that `model` (with `phase_field_length`); every reference is then re-evaluated with the
   same model.
4. **Budget.** Uniaxial: 48 simulations per design (about 4.4 GPU-hours each). Rose: 192 per design (about 18). Reference
   rows already computed under the same input are reused when you rerun with the same `output.directory`.
5. **Run** `crax certify input.json --output cert.json`.
6. **Check** `comparable_to_paper` (true only with the paper's model, protocol and full realization sets) and that every
   design in `designs[]` reports the same `resolved_input` apart from the design itself.

## Reading the output

For each reference in `comparisons[]`:

- `mean_specific_work.rel` (design / reference − 1) with `.ci95`, `.p`, `.p_holm`, `.won`;
- `cvar50_specific_work`: the same for $\mathrm{CVaR}_{0.5}$ (mean of the worse half), which can rank designs differently from
  the mean when their spreads differ;
- `mean_specific_peak_stress`;
- rose mode: `specific_work.mean`, `.cvar50` and `.worst_direction` (the worst direction has no interval, because the
  percentile bootstrap of a minimum is biased) and `specific_work.direction_dependence` ($D$ of the design and the
  reference, their ratio, one-sided $p$ for a smaller $D$ of the design); the same for `specific_peak_stress`.

Report effect sizes with intervals first; call a difference resolved only when its interval excludes zero. A reference on
a rectangular cell (the regular hexagon) has `paired: false`: it was compared on its own realizations with an unpaired
bootstrap and a permutation test, and has no `won` count.

Reference values from the paper (uniaxial along $x$, specific work, CRAX-WU against): SIMP-KU +10.8 % (−0.5 to +23.1),
running bond +6.7 % (0.0 to +13.8), squashed honeycomb −1.7 % (−9.6 to +6.8), regular hexagon +11.8 % (+4.0 to +20.2),
Voronoi foam +90.4 % (+66.1 to +119.0).

## Pitfalls

- Do not substitute the optimization protocol to save time; it biases work by tens of percent and can invert rankings.
  For a cheaper first look, pass a `realizations` subset (`seeds`, `samples`) and treat the result as exploratory.
- Holm adjustment runs across the references within each statistic; adding or removing references changes the adjusted
  $p$ values.
- A single-cell work advantage need not survive in larger structures (SI S8); peak-stress advantages transfer better.
- The canonical cells do not satisfy the local-volume constraint; a constrained design is held to a stricter standard.
