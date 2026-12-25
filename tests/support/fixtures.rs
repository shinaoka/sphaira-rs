use std::ffi::OsStr;
use std::path::PathBuf;

/// Returns the fixture directory from `SPHAIRA_FIXTURES_DIR`, or `None` after printing a skip
/// message when the variable is unset and `SPHAIRA_REQUIRE_FIXTURES` is not `"1"`.
///
/// # Panics
///
/// Panics if `SPHAIRA_FIXTURES_DIR` is set to a path that is not a directory, or if it is unset
/// while `SPHAIRA_REQUIRE_FIXTURES=1`.
pub(crate) fn fixtures_root(label: &str) -> Option<PathBuf> {
    if let Some(raw) = std::env::var_os("SPHAIRA_FIXTURES_DIR") {
        let root = PathBuf::from(raw);
        assert!(
            root.is_dir(),
            "SPHAIRA_FIXTURES_DIR={} is not a directory; nothing can be compared",
            root.display()
        );
        return Some(root);
    }
    assert!(
        std::env::var_os("SPHAIRA_REQUIRE_FIXTURES").as_deref() != Some(OsStr::new("1")),
        "SPHAIRA_REQUIRE_FIXTURES=1; set SPHAIRA_FIXTURES_DIR to the fixture directory"
    );
    eprintln!("SKIPPED {label}: set SPHAIRA_FIXTURES_DIR; nothing was compared");
    None
}
