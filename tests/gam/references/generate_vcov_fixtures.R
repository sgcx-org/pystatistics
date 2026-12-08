#!/usr/bin/env Rscript
# Generate coefficient-covariance reference fixtures for pystatistics/gam.
#
# Reference: mgcv, vcov(gam) with its default freq = FALSE, i.e. the Bayesian
# posterior covariance Vp = scale * (X'WX + S_lambda)^{-1} (smoothing
# parameters treated as fixed; not the frequentist Ve, nor the corrected Vc).
#
# Smooths use bs = "cr", whose penalty construction and sp scaling PyStatistics
# reproduces exactly, so each case also stores mgcv's selected sp: the Python
# test refits AT those sp to compare the covariance formula itself, and also
# refits with its own REML selection to compare end to end.
#
# Row/column order of vcov is mgcv's coefficient order: the parametric
# columns, then each smooth's basis coefficients (names "s(x1).1", ...).
#
# Usage: Rscript generate_vcov_fixtures.R   (writes vcov_reference.json)

suppressMessages({
  library(mgcv)
  library(jsonlite)
})

set.seed(20261207)
n <- 300
x1 <- runif(n)
x2 <- runif(n)
z <- rnorm(n)
f1 <- sin(2 * pi * x1)
f2 <- 0.8 * (x2 - 0.5)^2 * 8 - 0.6
d <- data.frame(x1, x2, z)
d$y_gauss <- 1 + 0.5 * z + f1 + f2 + rnorm(n, 0, 0.4)
d$y_pois <- rpois(n, exp(0.5 + 0.3 * z + 0.6 * f1))
d$y_binom <- rbinom(n, 1, plogis(0.2 + 0.5 * z + 1.2 * f1))

case <- function(fit, y, family, k) {
  V <- vcov(fit)                      # freq = FALSE: Vp
  stopifnot(isTRUE(all.equal(unname(V), unname(fit$Vp))), all(is.finite(V)))
  list(
    family = family, k = k,
    param_names = c("(Intercept)", "z"),
    names = names(coef(fit)),
    X = unname(cbind(1, d$z)), y = unname(y),
    x1 = unname(d$x1), x2 = unname(d$x2),
    sp = unname(fit$sp),
    coefficients = unname(coef(fit)),
    vcov = unname(V),
    standard_errors = unname(sqrt(diag(V)))
  )
}

k <- c(10, 8)
reference <- list(
  r_version = R.version.string,
  mgcv_version = as.character(packageVersion("mgcv")),
  gaussian = case(gam(y_gauss ~ z + s(x1, bs = "cr", k = 10) +
                        s(x2, bs = "cr", k = 8), data = d, method = "REML"),
                  d$y_gauss, "gaussian", k),
  poisson = case(gam(y_pois ~ z + s(x1, bs = "cr", k = 10) +
                       s(x2, bs = "cr", k = 8), data = d, family = poisson,
                     method = "REML"),
                 d$y_pois, "poisson", k),
  binomial = case(gam(y_binom ~ z + s(x1, bs = "cr", k = 10) +
                        s(x2, bs = "cr", k = 8), data = d, family = binomial,
                      method = "REML"),
                  d$y_binom, "binomial", k)
)

out <- file.path(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE))), "vcov_reference.json")
write_json(reference, out, digits = NA, auto_unbox = TRUE, null = "null",
           matrix = "rowmajor", pretty = FALSE)
cat("wrote", out, "\n")
