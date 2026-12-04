# How AF density was checked

The vectorized exact interval calculation agreed with the earlier interval implementation to within 1e-10 on 390 seeded fixtures. Seven cases also agreed with an independent midpoint quadrature within 0.0002. The targeted checks cover no AF, continuous AF, unknown rhythm, single short and long runs, translation and scale, different concentration at the same burden, similar density with different run counts, brief label changes, and changing the observation window. The primary calculation leaves undefined density missing and preserves physical elapsed time.

The author-grid benchmark used exact fractional occupancy in 12 clinical windows, then applied the whole-bin search used by the published reference code. The comparisons at 60-, 10- and 1-second bins separate the effect of discretization from the exact envelope calculation. The source code and its conventions are discussed in the [methodological comparison](../literature/methodological_summary.md).

[Independent quadrature fixtures](density_reference_validation.csv) · [Author-grid comparisons](author_reference_comparison.csv)
