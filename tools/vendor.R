#!/usr/bin/env Rscript
# Release staging for the CRAN tarball.
#
# Usage (from the repository root):
#   Rscript tools/vendor.R                 # stage + build staging/xsolver_<ver>.tar.gz
#   Rscript tools/vendor.R --sync-authors  # also update inst/AUTHORS in checkout
#   Rscript tools/vendor.R --check         # ... and run R CMD check --as-cran offline

args <- commandArgs(trailingOnly = TRUE)
run_check <- "--check" %in% args
sync_authors <- "--sync-authors" %in% args
max_mb <- 5

root <- normalizePath(".", mustWork = TRUE)
desc <- read.dcf(file.path(root, "DESCRIPTION"))
if (desc[1L, "Package"] != "xsolver") stop("run from the xsolver repository root", call. = FALSE)
pkg_version <- desc[1L, "Version"]
r_bin <- file.path(R.home("bin"), "R")

run <- function(cmd, args, wd = NULL, env = character()) {
  if (!is.null(wd)) {
    old <- setwd(wd)
    on.exit(setwd(old), add = TRUE)
  }
  status <- system2(cmd, args, env = env)
  if (!identical(status, 0L)) {
    stop(sprintf("'%s %s' failed (exit %s)", cmd, paste(args, collapse = " "), status),
         call. = FALSE)
  }
  invisible(TRUE)
}

stage_root <- file.path(root, "staging")
unlink(stage_root, recursive = TRUE)
dir.create(stage_root)
stage_root <- normalizePath(stage_root)
tmp <- tempfile("xsolver-stage-")
dir.create(tmp)
on.exit(unlink(tmp, recursive = TRUE), add = TRUE)

# 1. Package the core crate ---------------------------------------------------
run("cargo", c("package", "--quiet", "--no-verify", "--allow-dirty",
               "--package", "xsolver-core",
               "--manifest-path", shQuote(file.path(root, "Cargo.toml")),
               "--target-dir", shQuote(file.path(tmp, "target"))))
crate_file <- list.files(file.path(tmp, "target", "package"),
                         pattern = "^xsolver-core-.*\\.crate$", full.names = TRUE)
if (length(crate_file) != 1L) stop("could not locate packaged xsolver-core .crate", call. = FALSE)

# 2. Source tarball of the checkout (honours .Rbuildignore) -------------------
build1 <- file.path(tmp, "build1")
dir.create(build1)
run(r_bin, c("CMD", "build", "--no-build-vignettes", "--no-manual", shQuote(root)), wd = build1)
utils::untar(list.files(build1, "\\.tar\\.gz$", full.names = TRUE), exdir = stage_root)
pkg_dir <- file.path(stage_root, "xsolver")
rust_dir <- file.path(pkg_dir, "src", "rust")

# 3. Embed xsolver-core and rewrite the path dependency -----------------------
unpack <- file.path(tmp, "crate")
dir.create(unpack)
utils::untar(crate_file, exdir = unpack)
core_src <- list.dirs(unpack, recursive = FALSE)
unlink(file.path(core_src, c("Cargo.toml.orig", ".cargo_vcs_info.json")))
core_dst <- file.path(rust_dir, "xsolver-core")
dir.create(core_dst)
ok <- file.copy(list.files(core_src, full.names = TRUE, all.files = TRUE, no.. = TRUE),
                core_dst, recursive = TRUE)
if (!all(ok)) stop("failed to copy xsolver-core into the staged package", call. = FALSE)

core_manifest <- file.path(core_dst, "Cargo.toml")
clines <- readLines(core_manifest, warn = FALSE)
drop_section <- function(lines, pattern) {
  heads <- grep(pattern, lines)
  keep <- rep(TRUE, length(lines))
  for (h in heads) {
    if (h < length(lines)) {
      nxt <- grep("^\\[", lines[(h + 1L):length(lines)])
      end <- if (length(nxt)) h + nxt[1L] - 1L else length(lines)
    } else {
      end <- h
    }
    keep[h:end] <- FALSE
  }
  lines[keep]
}
clines <- drop_section(
  clines,
  "^\\[(\\[)?((target\\.[^]]+\\.)?(dev-dependencies|test|bench|example))"
)
clines <- clines[nzchar(clines)]
writeLines(clines, core_manifest)

manifest <- file.path(rust_dir, "Cargo.toml")
lines <- readLines(manifest, warn = FALSE)
tag <- grep("#\\s*@xsolver-core-path\\s*$", lines)
if (length(tag) != 1L) stop("expected exactly one '# @xsolver-core-path' line", call. = FALSE)
lines[tag] <- sub('path\\s*=\\s*"[^"]*"', 'path = "xsolver-core"', lines[tag])
writeLines(lines, manifest)

# 4. Vendor registry dependencies + inst/AUTHORS -------------------------------
vendor_dir <- file.path(rust_dir, "vendor")
run("cargo", c("vendor", "--quiet", "--locked", "--manifest-path", shQuote(manifest),
               shQuote(vendor_dir)))

extract_package_section <- function(lines) {
  pkg_start <- grep("^\\[package\\]\\s*$", lines)
  if (!length(pkg_start)) return(lines)
  start_idx <- pkg_start[1L] + 1L
  if (start_idx > length(lines)) return(character(0))
  rest <- lines[start_idx:length(lines)]
  next_sec <- grep("^\\[", rest)
  if (length(next_sec)) {
    if (next_sec[1L] == 1L) return(character(0))
    rest <- rest[1L:(next_sec[1L] - 1L)]
  }
  rest
}

extract_field <- function(lines, key) {
  hit <- grep(paste0("^\\s*", key, "\\s*="), lines, value = TRUE)
  if (!length(hit)) return("")
  val <- sub(paste0("^\\s*", key, "\\s*=\\s*"), "", hit[1L])
  val <- sub("\\s*#.*$", "", val)
  gsub('^[\'"]|[\'"]$', "", trimws(val))
}

extract_authors <- function(pkg_lines, crate_name) {
  auth_idx <- grep("^\\s*authors\\s*=\\s*\\[", pkg_lines)
  if (!length(auth_idx)) {
    return(sprintf("The %s contributors", crate_name))
  }
  start_i <- auth_idx[1L]
  end_rel <- grep("\\]", pkg_lines[start_i:length(pkg_lines)])
  end_i <- if (length(end_rel)) start_i + end_rel[1L] - 1L else length(pkg_lines)
  joined <- paste(pkg_lines[start_i:end_i], collapse = " ")
  raw <- sub("^\\s*authors\\s*=\\s*\\[", "", joined)
  raw <- sub("\\][^\\]]*$", "", raw)

  m <- gregexpr('"([^"\\\\]|\\\\.)*"|\'([^\'\\\\]|\\\\.)*\'', raw, perl = TRUE)
  items <- regmatches(raw, m)[[1L]]
  if (!length(items)) {
    return(sprintf("The %s contributors", crate_name))
  }
  cleaned <- vapply(items, function(s) {
    s <- gsub('^[\'"]|[\'"]$', "", s)
    s <- gsub("<[^>]*>", "", s)
    s <- gsub("\\\\\"", "\"", s)
    trimws(gsub("\\s+", " ", s))
  }, character(1L), USE.NAMES = FALSE)
  cleaned <- cleaned[nzchar(cleaned)]
  if (!length(cleaned)) {
    return(sprintf("The %s contributors", crate_name))
  }
  paste(unique(cleaned), collapse = ", ")
}

crates <- c(sort(list.dirs(vendor_dir, full.names = TRUE, recursive = FALSE)), core_dst)
entries <- character(0)

for (crate_path in crates) {
  toml_path <- file.path(crate_path, "Cargo.toml")
  if (!file.exists(toml_path)) next
  cl <- readLines(toml_path, warn = FALSE, encoding = "UTF-8")
  pkg_lines <- extract_package_section(cl)

  nm <- extract_field(pkg_lines, "name")
  if (!nzchar(nm)) nm <- basename(crate_path)
  ver <- extract_field(pkg_lines, "version")
  lic <- extract_field(pkg_lines, "license")
  if (!nzchar(lic)) {
    lic_file <- extract_field(pkg_lines, "license-file")
    lic <- if (nzchar(lic_file)) paste0("file ", lic_file) else "unspecified"
  }
  auth <- extract_authors(pkg_lines, nm)
  entries <- c(entries, sprintf("- %s %s (%s): %s", nm, ver, lic, auth))

  unlink(file.path(crate_path, c(".github", ".circleci")), recursive = TRUE)
  if (!any(grepl("^\\s*\\[\\[(test|bench|example)\\]\\]", cl))) {
    unlink(file.path(crate_path, c("tests", "benches", "examples")), recursive = TRUE)
  }
  checksum_path <- file.path(crate_path, ".cargo-checksum.json")
  if (file.exists(checksum_path)) {
    cs_txt <- paste(readLines(checksum_path, warn = FALSE, encoding = "UTF-8"), collapse = "")
    pkg_m <- regmatches(cs_txt, regexpr('"package"\\s*:\\s*"[0-9a-fA-F]+"', cs_txt))
    new_cs <- if (length(pkg_m) && nzchar(pkg_m[1L])) {
      paste0('{"files":{},', pkg_m[1L], "}")
    } else {
      '{"files":{},"package":null}'
    }
    writeLines(new_cs, checksum_path, useBytes = TRUE)
  }
}

dir.create(file.path(pkg_dir, "inst"), showWarnings = FALSE)
authors <- c(
  "Authors of vendored Rust crates and embedded tables included in xsolver:",
  "",
  entries,
  "- Joe and Kuo (2008) Sobol direction numbers (new-joe-kuo-6.21201, BSD): Stephen Joe, Frances Y. Kuo"
)
writeLines(authors, file.path(pkg_dir, "inst", "AUTHORS"), useBytes = TRUE)
checkout_authors <- file.path(root, "inst", "AUTHORS")
if (sync_authors) {
  dir.create(file.path(root, "inst"), showWarnings = FALSE)
  writeLines(authors, checkout_authors, useBytes = TRUE)
} else if (!file.exists(checkout_authors) ||
           !identical(readLines(checkout_authors, warn = FALSE), authors)) {
  warning("inst/AUTHORS in the checkout is out of date; run Rscript tools/vendor.R --sync-authors",
          call. = FALSE)
}

local({
  old <- setwd(rust_dir)
  on.exit(setwd(old))
  suppressWarnings(
    utils::tar("vendor.tar.xz", "vendor", compression = "xz",
               compression_level = 9, tar = "internal")
  )
})
unlink(vendor_dir, recursive = TRUE)

# 5. Build the CRAN tarball -----------------------------------------------------
run(r_bin, c("CMD", "build", "--no-build-vignettes", "--no-manual", shQuote(pkg_dir)),
    wd = stage_root)
tarball <- file.path(stage_root, sprintf("xsolver_%s.tar.gz", pkg_version))
size_mb <- file.info(tarball)$size / 1024^2
message(sprintf("Built %s (%.2f MB, %d vendored crates).", tarball, size_mb, length(entries)))
if (size_mb > max_mb) stop(sprintf("tarball exceeds %d MB", max_mb), call. = FALSE)

# 6. Offline CRAN check ---------------------------------------------------------
if (run_check) {
  run(r_bin, c("CMD", "check", "--as-cran", "--no-manual", shQuote(basename(tarball))),
      wd = stage_root,
      env = c("CARGO_NET_OFFLINE=true", "_R_CHECK_LIMIT_CORES_=true",
              "_R_CHECK_CRAN_INCOMING_REMOTE_=false"))
  log <- readLines(file.path(stage_root, "xsolver.Rcheck", "00check.log"), warn = FALSE)
  status <- tail(grep("^Status:", log, value = TRUE), 1L)
  message(status)
  if (any(grepl("ERROR|WARNING", status))) stop("R CMD check failed: ", status, call. = FALSE)
}
