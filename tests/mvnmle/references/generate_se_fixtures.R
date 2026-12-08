#!/usr/bin/env Rscript
# Generate standard-error reference fixtures for pystatistics/mvnmle.
#
# Reference: lavaan, saturated model (all means, variances and covariances
# free), missing = "ml", observed information. lavaan's
# observed.information = "h1" is the analytic observed information of the
# unrestricted model, the quantity MVNSolution.vcov inverts. Do NOT switch
# to observed.information = "hessian": that differentiates the gradient
# numerically and is off by up to ~30% on the ill-conditioned missvals fit
# (checked against an exact autodiff Hessian).
#
# Parameter order matches pystatistics: means, then vech(Sigma) in
# np.tril_indices order, labelled mean[a], var[a], cov[a,b].
#
# Usage: Rscript generate_se_fixtures.R   (writes se_lavaan_reference.json)

suppressMessages({
  library(lavaan)
  library(mvnmle)
  library(jsonlite)
})

data(missvals)
data(apple)

# Simulated MAR data on very different column scales.
set.seed(20261207)
n <- 300
L <- chol(matrix(c(1, .5, .3, .2,  .5, 1, .4, .1,  .3, .4, 1, .35,
                   .2, .1, .35, 1), 4))
Z <- matrix(rnorm(n * 4), n) %*% L
X <- sweep(Z, 2, c(1, 10, 0.1, 1000), "*")
X <- sweep(X, 2, c(5, -20, 0.3, 1e4), "+")
colnames(X) <- c("a", "b", "c", "d")
X[Z[, 1] > 0.5 & runif(n) < .6, "b"] <- NA
X[Z[, 1] < -0.3 & runif(n) < .5, "c"] <- NA
X[runif(n) < .15, "d"] <- NA

sets <- list(apple = as.data.frame(apple),
             missvals = as.data.frame(missvals),
             mar_scaled = as.data.frame(X))

reference <- list()
for (nm in names(sets)) {
  d <- sets[[nm]]
  v <- colnames(d) <- make.names(colnames(d))
  p <- length(v)
  pr <- combn(v, 2)
  model <- paste(c(paste(v, "~~", v),
                   paste(pr[1, ], "~~", pr[2, ]),
                   paste(v, "~ 1")), collapse = "\n")
  fit <- lavaan(model, data = d, missing = "ml", estimator = "ML",
                information = "observed", observed.information = "h1",
                se = "standard", fixed.x = FALSE)
  stopifnot(lavInspect(fit, "converged"))
  pe <- parameterEstimates(fit)
  ss <- standardizedSolution(fit)
  pick <- function(tab, a, b, op, col) {
    m <- tab$op == op & ((tab$lhs == a & tab$rhs == b) |
                         (tab$lhs == b & tab$rhs == a))
    tab[[col]][m]
  }
  labels <- paste0("mean[", v, "]")
  est <- sapply(v, function(a) pe$est[pe$lhs == a & pe$op == "~1"])
  se <- sapply(v, function(a) pe$se[pe$lhs == a & pe$op == "~1"])
  corr <- corr_se <- matrix(0, p, p)
  diag(corr) <- 1
  for (i in seq_len(p)) for (j in seq_len(i)) {
    a <- v[i]; b <- v[j]
    labels <- c(labels, if (i == j) paste0("var[", a, "]")
                        else paste0("cov[", a, ",", b, "]"))
    est <- c(est, pick(pe, a, b, "~~", "est"))
    se <- c(se, pick(pe, a, b, "~~", "se"))
    if (i != j) {
      corr[i, j] <- corr[j, i] <- pick(ss, a, b, "~~", "est.std")
      corr_se[i, j] <- corr_se[j, i] <- pick(ss, a, b, "~~", "se")
    }
  }
  reference[[nm]] <- list(
    names = v,
    data = unname(as.matrix(d)),
    parameter_names = labels,
    estimates = unname(est),
    standard_errors = unname(se),
    correlation = corr,
    correlation_standard_errors = corr_se
  )
}

reference$meta <- list(
  generator = "generate_se_fixtures.R",
  r_version = R.version.string,
  lavaan_version = as.character(packageVersion("lavaan")),
  options = "missing='ml', information='observed', observed.information='h1'"
)
write_json(reference, "se_lavaan_reference.json", digits = NA,
           na = "null", auto_unbox = TRUE, pretty = TRUE, matrix = "rowmajor")
cat("Wrote se_lavaan_reference.json\n")
