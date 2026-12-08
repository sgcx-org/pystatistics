#!/usr/bin/env Rscript
# Generate coefficient-covariance reference fixtures for coxph in
# pystatistics/survival.
#
# Reference: survival::coxph, vcov(fit) = fit$var: the inverse observed
# information of the partial likelihood, or the Lin-Wei sandwich for a
# robust / clustered fit (then fit$naive.var holds the model-based one).
# Cases cover Efron and Breslow ties, strata, robust and clustered variance,
# and counting-process (start, stop] data.
#
# Each case stores its inputs, so the Python test refits the same problem.
# Row/column order of vcov is the column order of X.
#
# Usage: Rscript generate_vcov_fixtures.R   (writes vcov_reference.json)

suppressMessages({
  library(survival)
  library(jsonlite)
})

set.seed(20261207)
n <- 150
x1 <- rnorm(n)
x2 <- rbinom(n, 1, 0.4)
x3 <- runif(n, 0, 10) + 0.5 * x1
X <- cbind(x1 = x1, x2 = x2, x3 = x3)
lp <- 0.6 * x1 - 0.5 * x2 + 0.08 * x3
# Integer-rounded times give genuine ties, so Efron and Breslow differ.
time <- ceiling(rexp(n, exp(lp) / 8))
cens <- ceiling(rexp(n, 1 / 15))
event <- as.integer(time <= cens)
time <- pmin(time, cens)
strata_g <- sample(1:3, n, replace = TRUE)
cluster_g <- rep(seq_len(n / 3), each = 3)

# Counting-process data: each subject split at its midpoint, with a covariate
# that changes value at the split.
cp_start <- c(rep(0, n), time / 2)
cp_stop <- c(time / 2, time)
cp_event <- c(rep(0L, n), event)
cp_X <- rbind(X, cbind(x1 = x1 + 0.5, x2 = x2, x3 = x3))
cp_id <- c(seq_len(n), seq_len(n))

case <- function(fit, time, event, X, ties, strata = NULL, start = NULL,
                 robust = FALSE, cluster = NULL) {
  V <- vcov(fit)
  stopifnot(all(is.finite(V)))
  list(
    ties = ties, robust = robust,
    names = colnames(X),
    time = unname(time), event = unname(event), X = unname(X),
    strata = strata, start = start, cluster = cluster,
    coefficients = unname(coef(fit)),
    vcov = unname(V),
    naive_vcov = if (is.null(fit$naive.var)) NULL else unname(fit$naive.var),
    standard_errors = unname(sqrt(diag(V)))
  )
}

ctrl <- coxph.control(eps = 1e-10, iter.max = 50)
reference <- list(
  r_version = R.version.string,
  survival_version = as.character(packageVersion("survival")),
  efron = case(coxph(Surv(time, event) ~ X, ties = "efron", control = ctrl),
               time, event, X, "efron"),
  breslow = case(coxph(Surv(time, event) ~ X, ties = "breslow",
                       control = ctrl),
                 time, event, X, "breslow"),
  stratified = case(coxph(Surv(time, event) ~ X + strata(strata_g),
                          control = ctrl),
                    time, event, X, "efron", strata = strata_g),
  robust = case(coxph(Surv(time, event) ~ X, robust = TRUE, control = ctrl),
                time, event, X, "efron", robust = TRUE),
  cluster = case(coxph(Surv(time, event) ~ X, cluster = cluster_g,
                       control = ctrl),
                 time, event, X, "efron", robust = TRUE, cluster = cluster_g),
  counting = case(coxph(Surv(cp_start, cp_stop, cp_event) ~ cp_X,
                        control = ctrl),
                  cp_stop, cp_event, cp_X, "efron", start = cp_start)
)

out <- file.path(dirname(sub("--file=", "",
  grep("--file=", commandArgs(FALSE), value = TRUE))), "vcov_reference.json")
write_json(reference, out, digits = NA, auto_unbox = TRUE, null = "null",
           matrix = "rowmajor", pretty = FALSE)
cat("wrote", out, "\n")
