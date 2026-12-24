test_that("ABI v1 vtable is reachable from LinkingTo consumers", {
  skip_if_not_installed("xsolverabidummy")
  abi_fn <- getExportedValue("xsolverabidummy", "abi_styblinski_demo")
  r <- abi_fn(32L, 2L, 7)
  s <- xsolver:::xsolver_abi_selftest(32L, 2L, 7, 0L)
  expect_identical(r[1:6], s[1:6])
  expect_identical(r[8:11], s[8:11])
  expect_lte(r[[7L]], 2)
})
