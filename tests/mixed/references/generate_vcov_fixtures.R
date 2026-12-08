#!/usr/bin/env Rscript
# Generate fixed-effect covariance reference fixtures for pystatistics/mixed.
#
# Reference: lme4, the package the mixed module is validated against.
#   * LMM: vcov(lmer) = sigma^2 (X'V*^{-1}X)^{-1} at the REML/ML estimates.
#   * GLMM: vcov(glmer, use.hessian = FALSE), the inverse of the fixed-effect
#     Schur complement at the conditional mode (the RX-based covariance
#     pystatistics reports). lme4's default use.hessian = TRUE inverts a
#     finite-difference Hessian over (theta, beta) jointly; it is stored too
#     (vcov_hessian), for information only.
#
# Each case stores its inputs, so the Python test refits the same problem.
# Row/column order of vcov is the column order of X.
#
# Usage: Rscript generate_vcov_fixtures.R   (writes vcov_reference.json)

suppressMessages({
  library(lme4)
  library(jsonlite)
})

set.seed(20261207)
n_g <- 25
n_per <- 8
n <- n_g * n_per
g <- rep(seq_len(n_g), each = n_per)
h <- sample(seq_len(12), n, replace = TRUE)          # crossed factor
x1 <- rnorm(n)
x2 <- runif(n, 0, 4) + 0.4 * x1                       # correlated predictor
X <- cbind("(Intercept)" = 1, x1 = x1, x2 = x2)
b0 <- rnorm(n_g, 0, 1.0)
b1 <- rnorm(n_g, 0, 0.5)
c0 <- rnorm(12, 0, 0.7)
y_int <- 1 + 2 * x1 - 0.5 * x2 + b0[g] + rnorm(n)
y_slope <- 1 + 2 * x1 - 0.5 * x2 + b0[g] + b1[g] * x1 + rnorm(n)
y_cross <- 1 + 2 * x1 - 0.5 * x2 + b0[g] + c0[h] + rnorm(n)
eta <- -0.3 + 0.8 * x1 - 0.2 * x2 + 0.8 * b0[g]
y_bin <- rbinom(n, 1, plogis(eta))
y_pois <- rpois(n, exp(0.2 + 0.4 * x1 + 0.1 * x2 + 0.5 * b0[g]))

lmm_case <- function(fit, y, groups, slope = FALSE) {
  V <- as.matrix(vcov(fit))
  list(
    reml = isREML(fit), slope = slope,
    names = colnames(X), X = unname(X), y = unname(y), groups = groups,
    coefficients = unname(fixef(fit)),
    vcov = unname(V),
    standard_errors = unname(sqrt(diag(V)))
  )
}

glmm_case <- function(fit, y, family) {
  V <- as.matrix(vcov(fit, use.hessian = FALSE))
  list(
    family = family,
    names = colnames(X), X = unname(X), y = unname(y), groups = list(g = g),
    coefficients = unname(fixef(fit)),
    vcov = unname(V),
    standard_errors = unname(sqrt(diag(V))),
    vcov_hessian = unname(as.matrix(vcov(fit)))
  )
}

ctrl <- lmerControl(optimizer = "bobyqa",
                    optCtrl = list(rhobeg = 0.2, rhoend = 1e-10))
gctrl <- glmerControl(optimizer = "bobyqa",
                      optCtrl = list(rhobeg = 0.2, rhoend = 1e-10))
reference <- list(
  r_version = R.version.string,
  lme4_version = as.character(packageVersion("lme4")),
  lmm_intercept_reml = lmm_case(
    lmer(y_int ~ x1 + x2 + (1 | g), REML = TRUE, control = ctrl),
    y_int, list(g = g)),
  lmm_intercept_ml = lmm_case(
    lmer(y_int ~ x1 + x2 + (1 | g), REML = FALSE, control = ctrl),
    y_int, list(g = g)),
  lmm_slope = lmm_case(
    lmer(y_slope ~ x1 + x2 + (1 + x1 | g), REML = TRUE, control = ctrl),
    y_slope, list(g = g), slope = TRUE),
  lmm_crossed = lmm_case(
    lmer(y_cross ~ x1 + x2 + (1 | g) + (1 | h), REML = TRUE, control = ctrl),
    y_cross, list(g = g, h = h)),
  glmm_binomial = glmm_case(
    glmer(y_bin ~ x1 + x2 + (1 | g), family = binomial, control = gctrl),
    y_bin, "binomial"),
  glmm_poisson = glmm_case(
    glmer(y_pois ~ x1 + x2 + (1 | g), family = poisson, control = gctrl),
    y_pois, "poisson")
)

out <- file.path(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE))), "vcov_reference.json")
write_json(reference, out, digits = NA, auto_unbox = TRUE, null = "null",
           matrix = "rowmajor", pretty = FALSE)
cat("wrote", out, "\n")
