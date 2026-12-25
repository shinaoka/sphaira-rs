use std::path::PathBuf;

pub(crate) fn fixtures_root() -> Option<PathBuf> {
    std::env::var_os("SPHAIRA_FIXTURES_DIR").map(PathBuf::from)
}
