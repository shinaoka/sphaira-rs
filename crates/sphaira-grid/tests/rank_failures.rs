//! Force terms with simulated ranks: one invalid rank must not leave the others waiting.

use sphaira_comm::SimComm;

#[path = "common/rank_failures.rs"]
mod rank_failures;

#[test]
fn one_invalid_rank_fails_the_forces_on_every_rank() {
    // Four ranks for two atoms: some ranks own no atoms.
    for p in [1, 2, 3, 4] {
        SimComm::run(p, |comm| rank_failures::check(comm));
    }
}
