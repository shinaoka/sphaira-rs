# Graphite4 under strain: sphaira-rs against the reference (sphaira-rs#113)

Probe, not for merging. The branch changes `sphaira-grid` in two ways: `SPHAIRA_PROBE_CONTINUOUS_PZ=1` shifts the
`r_s >= 1` branch of PZ81 so that the energy is continuous at `r_s = 1`, and every run prints the electrons of the
atomic densities on that side (`PROBE` lines).

The scripts expect this layout: this directory copied to `<work>/analysis`, `<work>/sphaira-rs` (f7ee8c7) and
`<work>/sphaira-probe` (this branch), each built with `cargo build --release -p sphaira-cli`.

1. `extract.py <issue.json> decks reference.json`: inputs and reference energies of the handover, from
   `gh issue view 15 -R shinaoka/ab-initio-common-rust-substrate --json comments`.
2. `run_all.py f32 <jobs>`, `run_all.py f64 <jobs>`, `run_all.py cont <jobs> [names]`.
3. `compare.py f32`: energies per term, central differences and fits. `pairs.py`: pairs near the cutoff.
4. `jumps.py out-f32`: energy minus the integrated stress. `continuous.py`: the same without the discontinuity.
