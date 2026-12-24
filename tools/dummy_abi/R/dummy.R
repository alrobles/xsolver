abi_styblinski_demo <- function(n_starts = 32L, n_threads = 2L, seed = 7) {
  .Call(
    "abi_styblinski_demo_impl",
    as.integer(n_starts),
    as.integer(n_threads),
    as.double(seed),
    PACKAGE = "xsolverabidummy"
  )
}
