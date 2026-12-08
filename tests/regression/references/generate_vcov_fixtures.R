#!/usr/bin/env Rscript
# Generate coefficient-covariance reference fixtures for pystatistics/regression.
#
# Reference: stats::vcov() on lm and glm fits. vcov(lm) is sigma^2 (X'WX)^{-1}
# with sigma^2 = RSS / df; vcov(glm) is dispersion * (X'WX)^{-1} at the final
# IRLS weights, with the Pearson dispersion for estimated-dispersion families
# (summary.glm's default) and 1 for binomial / Poisson.
#
# Every case stores its design matrix X (model.matrix, intercept included),
# response y and optional prior weights, so the Python test refits exactly
# the same problem. Row/column order of vcov is colnames(X).
#
# Usage: Rscript generate_vcov_fixtures.R   (writes vcov_reference.json)

suppressMessages(library(jsonlite))

set.seed(20261207)
n <- 120
x1 <- rnorm(n)
x2 <- runif(n, -1, 1)
x3 <- rnorm(n, 5, 2)               # different scale, correlated below
x3 <- x3 + 0.6 * x1
f <- factor(sample(c("a", "b", "c"), n, replace = TRUE))
d <- data.frame(x1, x2, x3, f)
w <- runif(n, 0.5, 2)

eta <- 0.4 + 0.8 * x1 - 0.5 * x2 + 0.1 * (x3 - 5) + c(a = 0, b = 0.3, c = -0.4)[f]
d$y_gauss <- 2 + 1.5 * x1 - x2 + 0.3 * x3 + c(a = 0, b = 1, c = -1)[f] + rnorm(n)
d$y_binom <- rbinom(n, 1, plogis(eta))
d$y_pois <- rpois(n, exp(eta))
d$y_gamma <- rgamma(n, shape = 3, rate = 3 / exp(eta))
# inverse Gaussian draws without extra packages (Michael, Schucany & Haas 1976)
rinvgauss <- function(mu, lambda) {
  nu <- rnorm(length(mu))^2
  x <- mu + mu^2 * nu / (2 * lambda) -
    mu / (2 * lambda) * sqrt(4 * mu * lambda * nu + mu^2 * nu^2)
  ifelse(runif(length(mu)) <= mu / (mu + x), x, mu^2 / x)
}
d$y_ig <- rinvgauss(exp(0.3 * eta + 1), lambda = 8)

rhs <- ~ x1 + x2 + x3 + f
X <- model.matrix(rhs, d)

case <- function(fit, y, family = NULL, link = NULL, weights = NULL) {
  V <- vcov(fit)
  stopifnot(identical(colnames(V), colnames(X)), all(is.finite(V)))
  list(
    family = family, link = link,
    names = colnames(X),
    X = unname(X), y = unname(y),
    weights = if (is.null(weights)) NULL else unname(weights),
    coefficients = unname(coef(fit)),
    vcov = unname(V),
    standard_errors = unname(sqrt(diag(V)))
  )
}

reference <- list(
  r_version = R.version.string,
  lm = case(lm(y_gauss ~ x1 + x2 + x3 + f, d), d$y_gauss),
  lm_weighted = case(lm(y_gauss ~ x1 + x2 + x3 + f, d, weights = w),
                     d$y_gauss, weights = w),
  glm_gaussian = case(glm(y_gauss ~ x1 + x2 + x3 + f, gaussian, d),
                      d$y_gauss, "gaussian", "identity"),
  glm_binomial = case(glm(y_binom ~ x1 + x2 + x3 + f, binomial, d),
                      d$y_binom, "binomial", "logit"),
  glm_binomial_probit = case(glm(y_binom ~ x1 + x2 + x3 + f,
                                 binomial(link = "probit"), d),
                             d$y_binom, "binomial", "probit"),
  glm_poisson = case(glm(y_pois ~ x1 + x2 + x3 + f, poisson, d),
                     d$y_pois, "poisson", "log"),
  glm_poisson_weighted = case(glm(y_pois ~ x1 + x2 + x3 + f, poisson, d,
                                  weights = w),
                              d$y_pois, "poisson", "log", weights = w),
  glm_gamma = case(glm(y_gamma ~ x1 + x2 + x3 + f, Gamma(link = "log"), d),
                   d$y_gamma, "gamma", "log"),
  glm_inverse_gaussian = case(glm(y_ig ~ x1 + x2 + x3 + f,
                                  inverse.gaussian(link = "log"), d),
                              d$y_ig, "inverse-gaussian", "log")
)

out <- file.path(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE))), "vcov_reference.json")
write_json(reference, out, digits = NA, auto_unbox = TRUE, null = "null",
           matrix = "rowmajor", pretty = FALSE)
cat("wrote", out, "\n")
