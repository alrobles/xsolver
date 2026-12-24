## R CMD check results

0 errors | 0 warnings | 0 notes

Verified offline (`CARGO_NET_OFFLINE=true`, `_R_CHECK_LIMIT_CORES_=true`) via `Rscript tools/vendor.R --check` and on GitHub Actions across Linux (`ubuntu-latest`), macOS (`macos-latest`), and Windows UCRT (`windows-latest`).

## Notes for CRAN maintainers

- The Rust crates.io dependencies (`savvy`, `libm`, etc.) are vendored into `src/rust/vendor.tar.xz` and unpacked portably during installation using R's internal `utils::untar()`; `src/rust/xsolver-core` contains the first-party `#![no_std]` core crate.
- All dependency Rust crate authors and licenses are listed in `inst/AUTHORS`.
