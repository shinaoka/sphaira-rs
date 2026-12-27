//! Checks `MpiPoissonSolver` against `LocalPoissonSolver` (issue #28: agreement to 1e-12
//! relative), with every rank solving the whole grid locally as the reference.
//!
//! `cargo build -p sphaira-grid --features mpi --example mpi_poisson_check`, then
//! `mpirun -n 3 target/debug/examples/mpi_poisson_check`. Intended for 2 to 6 ranks; it covers
//! every process grid `[p0, p1]` of the rank count, so both distributed axes are exercised.
//!
//! "Relative" means the maximum absolute difference over the grid divided by the maximum
//! absolute value of the reference.

use std::sync::Arc;

use num_complex::Complex;
use sphaira_comm::{Comm, MpiComm, SelfComm, SpeciesId, Spin};
use sphaira_grid::{
    CoulombCutoff, GIndexConvention, GridError, GridPartition, GridSpec, LocalPoissonSolver,
    MpiPoissonSolver, PoissonConfig, PoissonSolver, RealField, RecipField, SpectrumKind,
    hartree_energy_recip,
};
use sphaira_structure::Structure;

const TOLERANCE: f64 = 1e-12;
const QUANTITIES: [&str; 6] = [
    "potential",
    "energy",
    "forward FFT",
    "inverse FFT",
    "reciprocal energy",
    "Hartree stress",
];

fn spec(divisions: [usize; 3]) -> Arc<GridSpec> {
    let structure = Structure::new(
        [[5.0, 0.3, 0.1], [0.7, 4.6, 0.2], [0.4, 0.5, 6.1]],
        vec![[0.0, 0.0, 0.0]],
        vec![SpeciesId::new(0)],
        vec![[0.5, 0.5]],
    )
    .expect("valid structure");
    Arc::new(GridSpec::from_divisions(&structure, divisions, None).expect("valid divisions"))
}

fn relative<T: Copy>(got: &[T], want: &[T], scale: f64, norm: impl Fn(T, T) -> f64) -> f64 {
    assert_eq!(got.len(), want.len());
    let mut max = 0.0f64;
    for (&a, &b) in got.iter().zip(want) {
        let d = norm(a, b);
        // Any non-finite difference must fail the gate rather than being overwritten by a later
        // finite element.
        if !d.is_finite() {
            return if d.is_nan() { f64::NAN } else { f64::INFINITY };
        }
        if d > max {
            max = d;
        }
    }
    if !scale.is_finite() || scale <= 0.0 {
        return f64::NAN;
    }
    max / scale
}

fn abs_real(a: f64, b: f64) -> f64 {
    (a - b).abs()
}

fn abs_complex(a: Complex<f64>, b: Complex<f64>) -> f64 {
    (a - b).norm()
}

fn record(worst: &mut f64, value: f64) {
    if worst.is_nan() {
        return;
    }
    if value.is_nan() {
        *worst = f64::NAN;
        return;
    }
    if !worst.is_finite() {
        return;
    }
    if !value.is_finite() || value > *worst {
        *worst = value;
    }
}

/// One grid, process grid, configuration and spectrum kind.
fn check(
    comm: &MpiComm,
    divisions: [usize; 3],
    process_grid: [usize; 2],
    config: PoissonConfig,
    spectrum: SpectrumKind,
    worst: &mut [f64; 6],
) -> Result<(), GridError> {
    let spec = spec(divisions);
    let rank = comm.rank();
    let part = Arc::new(GridPartition::with_process_grid(divisions, process_grid)?);
    let serial = Arc::new(GridPartition::new(divisions, 1)?);
    let n = spec.n_points();
    let dn0: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.29).sin() + 0.3 * (i as f64 * 0.13).cos() + 0.2)
        .collect();
    let dn1: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.51).cos() - 0.2 * (i as f64 * 0.37).sin())
        .collect();

    let mut local = LocalPoissonSolver::with_spectrum(Arc::clone(&spec), config, spectrum)?;
    let mut dist = MpiPoissonSolver::with_spectrum(
        comm,
        Arc::clone(&spec),
        Arc::clone(&part),
        config,
        spectrum,
    )?;

    // Poisson solve.
    let full1 = RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&serial), 0, &[&dn0])?;
    let mine1 = RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part), rank, &[&dn0])?;
    let want = local.solve(&SelfComm, &full1)?;
    let got = dist.solve(comm, &mine1)?;
    let v_full = want.potential.spin_slice(Spin::new(0));
    let v_scale = v_full.iter().fold(0.0f64, |m, v| m.max(v.abs()));
    let v_mine =
        RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part), rank, &[v_full])?;
    record(
        &mut worst[0],
        relative(
            got.potential.raw_data(),
            v_mine.raw_data(),
            v_scale,
            abs_real,
        ),
    );
    record(
        &mut worst[1],
        (got.energy - want.energy).abs() / want.energy.abs(),
    );
    let again = dist.solve(comm, &mine1)?;
    assert_eq!(
        got.energy.to_bits(),
        again.energy.to_bits(),
        "repeatability"
    );
    assert!(
        got.potential
            .raw_data()
            .iter()
            .zip(again.potential.raw_data())
            .all(|(a, b)| a.to_bits() == b.to_bits()),
        "repeatability"
    );

    // Hartree stress: periodic kernel only, otherwise an error on every rank.
    let local_stress = local.hartree_stress(&SelfComm, &full1);
    let dist_stress = dist.hartree_stress(comm, &mine1);
    if config.cutoff == CoulombCutoff::None {
        let (expected, stress) = (local_stress?, dist_stress?);
        let scale = expected
            .as_flattened()
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        record(
            &mut worst[5],
            relative(
                stress.as_flattened(),
                expected.as_flattened(),
                scale,
                abs_real,
            ),
        );
        let again = dist.hartree_stress(comm, &mine1)?;
        assert!(
            stress
                .as_flattened()
                .iter()
                .zip(again.as_flattened())
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "repeatability"
        );
    } else {
        for result in [local_stress, dist_stress] {
            assert!(
                matches!(result, Err(GridError::InvalidParameter { .. })),
                "{result:?}"
            );
        }
    }

    for n_spin in [1, 2] {
        // Forward transform into the reciprocal pencil.
        let spins: [&[f64]; 2] = [&dn0, &dn1];
        let full = RealField::scatter_from_full(
            Arc::clone(&spec),
            Arc::clone(&serial),
            0,
            &spins[..n_spin],
        )?;
        let mine = RealField::scatter_from_full(
            Arc::clone(&spec),
            Arc::clone(&part),
            rank,
            &spins[..n_spin],
        )?;
        let want_recip = local.forward_fft(&SelfComm, &full)?;
        let got_recip = dist.forward_fft(comm, &mine)?;
        let n_recip = want_recip.partition().n_points();
        let slices: Vec<&[Complex<f64>]> = want_recip.raw_data().chunks_exact(n_recip).collect();
        let expected = RecipField::scatter_from_full(
            Arc::clone(&spec),
            Arc::clone(got_recip.partition()),
            rank,
            spectrum,
            config.g_convention,
            &slices,
        )?;
        let scale = want_recip
            .raw_data()
            .iter()
            .fold(0.0f64, |m, z| m.max(z.norm()));
        record(
            &mut worst[2],
            relative(
                got_recip.raw_data(),
                expected.raw_data(),
                scale,
                abs_complex,
            ),
        );
        if n_spin == 1 {
            let e = hartree_energy_recip(comm, &got_recip, config.cutoff)?;
            record(&mut worst[4], (e - want.energy).abs() / want.energy.abs());
        }

        // Inverse transform of a spectrum without conjugate symmetry: both solvers take the
        // real part (`grid-poisson-xc.md` §3.1).
        let arbitrary: Vec<Complex<f64>> = (0..n_spin * n_recip)
            .map(|i| Complex::new((i as f64 * 0.41).sin(), (i as f64 * 0.23).cos()))
            .collect();
        let want_input = RecipField::from_data(
            Arc::clone(&spec),
            Arc::clone(want_recip.partition()),
            0,
            n_spin,
            spectrum,
            config.g_convention,
            arbitrary.clone(),
        )?;
        let slices: Vec<&[Complex<f64>]> = arbitrary.chunks_exact(n_recip).collect();
        let got_input = RecipField::scatter_from_full(
            Arc::clone(&spec),
            Arc::clone(got_recip.partition()),
            rank,
            spectrum,
            config.g_convention,
            &slices,
        )?;
        let want_real = local.inverse_fft(&SelfComm, &want_input, Arc::clone(&serial))?;
        let got_real = dist.inverse_fft(comm, &got_input, Arc::clone(&part))?;
        let slices: Vec<&[f64]> = want_real.raw_data().chunks_exact(n).collect();
        let expected =
            RealField::scatter_from_full(Arc::clone(&spec), Arc::clone(&part), rank, &slices)?;
        let scale = want_real
            .raw_data()
            .iter()
            .fold(0.0f64, |m, v| m.max(v.abs()));
        record(
            &mut worst[3],
            relative(got_real.raw_data(), expected.raw_data(), scale, abs_real),
        );
    }
    Ok(())
}

/// A non-finite value on one rank only must fail the call on every rank, without a hang.
fn check_one_rank_error(comm: &MpiComm) -> Result<(), GridError> {
    let spec = spec([4, 6, 5]);
    let part = Arc::new(GridPartition::new(spec.divisions(), comm.size())?);
    let mut field = RealField::zeros(Arc::clone(&spec), Arc::clone(&part), comm.rank(), 1)?;
    if comm.rank() == 0 {
        field.raw_data_mut()[0] = f64::NAN;
    }
    let mut solver = MpiPoissonSolver::new(comm, spec, part, PoissonConfig::default())?;
    for result in [
        solver.solve(comm, &field).map(|_| ()),
        solver.forward_fft(comm, &field).map(|_| ()),
        solver.hartree_stress(comm, &field).map(|_| ()),
    ] {
        match result {
            Err(GridError::InvalidParameter { .. }) if comm.rank() == 0 => {}
            Err(GridError::PeerRankFailed) if comm.rank() != 0 => {}
            other => panic!("rank {}: unexpected {other:?}", comm.rank()),
        }
    }
    Ok(())
}

/// Non-finite differences must never be lost in `relative` or `record`.
fn check_relative_non_finite() {
    assert!(relative(&[f64::NAN, 0.0], &[0.0, 0.0], 1.0, abs_real).is_nan());
    assert!(relative(&[0.0, f64::NAN, 0.0], &[0.0, 0.0, 0.0], 1.0, abs_real).is_nan());
    assert!(!relative(&[f64::INFINITY, 0.0], &[0.0, 0.0], 1.0, abs_real).is_finite());
    assert!(
        relative(
            &[Complex::new(f64::NAN, 0.0), Complex::new(0.0, 0.0)],
            &[Complex::new(0.0, 0.0), Complex::new(0.0, 0.0)],
            1.0,
            abs_complex,
        )
        .is_nan()
    );
    let mut w = 0.0;
    record(&mut w, f64::NAN);
    record(&mut w, 0.0);
    assert!(w.is_nan());
    let mut w_inf = 0.0;
    record(&mut w_inf, f64::INFINITY);
    record(&mut w_inf, 0.0);
    assert!(!w_inf.is_finite());
}

/// Disagreement on `n_spin` across ranks must fail collectively with a message naming both counts.
fn check_spin_mismatch(comm: &MpiComm) -> Result<(), GridError> {
    if comm.size() < 2 {
        return Ok(());
    }
    let spec = spec([4, 6, 5]);
    let part = Arc::new(GridPartition::new(spec.divisions(), comm.size())?);
    let spectrum = SpectrumKind::HalfLastAxis;
    let recip_part = Arc::new(part.with_axis2_len(spectrum.recip_divisions(spec.divisions())[2])?);
    let n_spin = if comm.rank() == 0 { 1 } else { 2 };
    let real_field = RealField::zeros(Arc::clone(&spec), Arc::clone(&part), comm.rank(), n_spin)?;
    let recip_field = RecipField::zeros(
        Arc::clone(&spec),
        recip_part,
        comm.rank(),
        n_spin,
        spectrum,
        GIndexConvention::OpenMx,
    )?;
    let mut solver = MpiPoissonSolver::with_spectrum(
        comm,
        spec,
        Arc::clone(&part),
        PoissonConfig::default(),
        spectrum,
    )?;
    for (op, result) in [
        (
            "forward_fft",
            solver.forward_fft(comm, &real_field).map(|_| ()),
        ),
        (
            "inverse_fft",
            solver
                .inverse_fft(comm, &recip_field, Arc::clone(&part))
                .map(|_| ()),
        ),
    ] {
        match result {
            Err(err @ GridError::GridMismatch { .. }) => {
                let msg = err.to_string();
                assert!(
                    msg.contains("n_spin = 1") && msg.contains("n_spin = 2"),
                    "rank {}: {op} spin-mismatch message must name both counts, got: {msg}",
                    comm.rank()
                );
            }
            other => panic!("rank {}: {op} unexpected {other:?}", comm.rank()),
        }
    }
    Ok(())
}

fn main() -> Result<(), GridError> {
    let universe = mpi::initialize().expect("MPI initialization failed");
    let comm = MpiComm::from_communicator(universe.world());
    let p = comm.size();

    // Odd and even, all different; [2, 3, 4] leaves ranks without grid points when p > 2;
    // [1, 4, 5] has a singleton distributed axis.
    let grids = [[3, 4, 5], [5, 6, 4], [6, 5, 8], [2, 3, 4], [1, 4, 5]];
    let process_grids: Vec<[usize; 2]> = (1..=p)
        .filter(|&p0| p.is_multiple_of(p0))
        .map(|p0| [p0, p / p0])
        .collect();

    let mut worst = [0.0f64; 6];
    let mut cases = 0usize;
    for &divisions in &grids {
        for &process_grid in &process_grids {
            for cutoff in [CoulombCutoff::None, CoulombCutoff::SphericalAuto] {
                for g_convention in [GIndexConvention::OpenMx, GIndexConvention::Symmetric] {
                    for spectrum in [SpectrumKind::HalfLastAxis, SpectrumKind::Full] {
                        let config = PoissonConfig {
                            cutoff,
                            g_convention,
                        };
                        check(&comm, divisions, process_grid, config, spectrum, &mut worst)?;
                        cases += 1;
                    }
                }
            }
        }
    }
    check_relative_non_finite();
    check_one_rank_error(&comm)?;
    check_spin_mismatch(&comm)?;

    // Every rank sees every rank's maxima, so all ranks pass or fail together.
    let mut all = vec![0.0f64; QUANTITIES.len() * p];
    comm.allgatherv(&worst, &vec![QUANTITIES.len(); p], &mut all);
    for rank_worst in all.chunks(QUANTITIES.len()) {
        for (w, &v) in worst.iter_mut().zip(rank_worst) {
            record(w, v);
        }
    }
    if comm.rank() == 0 {
        println!("mpi_poisson_check: {cases} cases on {p} ranks, process grids {process_grids:?}");
        for (name, value) in QUANTITIES.iter().zip(worst) {
            println!("  max relative difference, {name}: {value:.3e}");
        }
    }
    assert!(
        worst.iter().all(|&v| v.is_finite() && v <= TOLERANCE),
        "distributed and local results differ by more than {TOLERANCE:e}: {worst:?}"
    );
    Ok(())
}
