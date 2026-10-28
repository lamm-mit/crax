# Recipe: compute a 12-direction rose and the direction dependence D

**Goal.** The direction means of specific work and specific peak stress over the full rose, and the direction
dependence $D$ of each, with intervals, as in Fig. 3 of the paper.

## Background

A uniaxial load along $\phi$ is the same as along $\phi + 180°$, so 12 directions, $0°$–$`165°`$ in $15°$ steps, cover
the rose with equal weights. The paper uses 16 realizations per direction (`certification_rose`), the **same** 16 at every
direction and for every square-cell design, so the rose is paired across directions and designs.

$D$ is the noise-corrected standard deviation of the log direction means. With $m_a$ the mean of the log response over
the $n$ realizations in direction $a$, weights $w_a = 1/12$ and $\Sigma$ the $12\times12$ covariance of the realization
vectors across directions,

$$\hat D^2 = \sum_a w_a (m_a - \bar m_w)^2 - \tfrac{1}{n}\mathop{\mathrm{tr}}\big[(\mathop{\mathrm{diag}}(w) - w w^\top)\Sigma\big], \qquad D = \sqrt{\max(\hat D^2, 0)}.$$

$D \approx$ the fractional variation between directions; $D = 0$ when directions differ no more than realizations do.
The swing is the maximum over the minimum of the 12 direction means. See
[../../docs/physics.md §13](../../docs/physics.md#13-certification-protocol-and-statistics).

## Steps

1. **Write the input** ([../examples/evaluate.json](../examples/evaluate.json)):

   ```json
   {
     "command": "evaluate",
     "design": {"name": "crax_womega"},
     "model": {"phase_field_length": 0.025},
     "realizations": {"set": "certification_rose"},
     "protocol": {"name": "certification"},
     "directions_deg": [0, 15, 30, 45, 60, 75, 90, 105, 120, 135, 150, 165],
     "output": {"directory": "runs/rose_crax_womega", "history": false}
   }
   ```

2. **Budget.** 192 simulations, about 18 GPU-hours. For a first look, use `"samples": [0]` (one sample of each of the
   four seeds, 48 simulations); with 4
   realizations per direction the noise floor of $D$ is higher, so always read the interval.
3. **Run** `crax evaluate input.json --output rose.json`. The run appends one row per direction and realization to
   `output.directory/rows.jsonl` and skips completed rows when restarted with the same input.
4. **Check** `rose.paired_across_directions` is true and `comparable_to_paper` is true (full set, certification
   protocol).

## Reading the output

- `rose.specific_work.D` with `.D_ci95`; `rose.specific_peak_stress.D` with `.D_ci95`; `rose.youngs_modulus.D`
  (deterministic).
- `.swing`, `.worst_direction_deg`, `.worst_direction_mean`, `.omnidirectional_mean`, `.omnidirectional_cvar50`.
- `directions[]`: the rose itself, for a polar plot (repeat $0°$ at $180°$ to close it).

Reference values from the paper (specific work, certification protocol, $\ell_{ch}/L = 1.64$): $D = 0.10$
(0.07–0.14) for CRAX-WΩ, 0.20 for the squashed honeycomb, 0.19 for the regular hexagon; peak-stress $D = 0.02$ for
CRAX-WΩ.

## Pitfalls

- **Discretization anisotropy.** Grid-aligned walls are favoured. Before interpreting a rose, check that
  symmetry-equivalent directions of a symmetric design agree within noise (for a mirror-symmetric cell, $\phi$ and
  $180° - \phi$). The regular hexagon fails this check: its equivalent directions differ by up to 1.76 in work.
- **Comparing $D$ between designs** needs the same protocol, $\ell$ and realization set. Compare the contrast with its
  interval (`crax certify` in rose mode reports it), not two point estimates.
- **Degenerate roses.** Cells with no transverse load path (SIMP-KU, SIMP-KU-LV) have direction means near zero at
  $90°$, so their log means and $D$ are undefined; report their worst direction instead.
- **The worst direction is a minimum of noisy means** and is biased low; with many directions it is more biased than with
  few. Do not compare worst directions across roses with different numbers of directions.
