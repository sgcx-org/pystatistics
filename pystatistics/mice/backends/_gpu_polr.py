"""
Batched proportional-odds (ordinal logistic) imputation on the GPU (MICE ``polr``).

GPU counterpart of ``methods/polr.py``, vectorized over the ``m`` imputation
chains. R mice's default for ordered factors: fit a cumulative-logit model
``P(Y <= j | x) = sigmoid(alpha_j - x'beta)`` of the K-level ordered target on the
predictors, draw the threshold+slope vector once from its posterior normal
approximation, compute category probabilities for the missing rows, and sample.

Faithful to the CPU path in two load-bearing details:

  * **Raw (unconstrained) threshold parameterization for the fit.** The fit
    optimizes ``raw = [alpha_0, log(alpha_1 - alpha_0), ...]`` (the same transform
    as ``_likelihood.raw_to_thresholds``), so the thresholds stay strictly ordered
    by construction — no clipping, no FP32 ordering hazard.
  * **Natural-coordinate posterior draw.** Exactly as ``methods/polr.py`` +
    ``OrdinalSolution.vcov``, which (since the issue #5 fix) is the
    natural-coordinate covariance ``MASS::polr`` reports — NOT the raw-coordinate
    one. The Hessian is observed in raw coordinates, so the raw-coordinate draw
    deviation ``L^{-T} z ~ N(0, H_raw^{-1})`` is mapped to natural coordinates by
    the raw->natural Jacobian ``J`` (delta method): ``J L^{-T} z ~ N(0,
    J H_raw^{-1} J^T) = vcov_natural``. Drawing in raw coordinates (the pre-fix
    behaviour) gives the wrong between-imputation threshold variance.

The CPU path fits with L-BFGS-B; here we use a **batched damped Newton in raw
coords**. The gradient and the (observed) Hessian come from autograd on the batched
NLL: because the chains are independent, differentiating ``grad[:, d].sum()`` once
gives Hessian row ``d`` for *every* chain, so ``P+1`` backward passes yield all ``m``
Hessians — no per-chain loop and no ``torch.func`` (unavailable on this MPS build).
The Newton solve goes through ``cholesky_ex`` + the shared device-split SPD apply
(matmul-series inverse on MPS). Each step is globalised by a per-chain backtracking
line search (``_backtracking_step``): the full Newton step is halved until the
penalised NLL decreases for that chain. This is load-bearing — without it the
*unpenalised thresholds* overshoot into the saturated tail of the cumulative logits
on imbalanced ordinals (a sparse extreme category under (quasi-)separation), the
gradient vanishes, and the iterate sticks at a degenerate ``|alpha| ~ 1e6`` fit that
assigns every missing row one category (issue #8). Per-chain convergence freezing;
bounded iterations. The step tolerance (checked on the DAMPED update) is floored at
1e-5 in FP32 — the fp64 tolerance of 1e-8 sits BELOW the fp32 solve/autograd noise
floor (measured ~1e-7-1.5e-6 stall on MPS well-identified fixtures), so without the
floor every fp32 fit burned the full 100-iteration budget of double-backward
Hessians without ever reporting convergence — on the real GSS/CSES survey configs
ALL pre-fix polr calls hit the cap. With the floor every measured chain converges
(zero capped calls: ~29 iters/call on GSS, ~5 on CSES and well-identified
fixtures; the polyreg/logreg/multinom floor).

This is the heaviest GPU method (autograd double-backward per Newton step); an
analytical Hessian is a possible future optimization. Like the CPU method there is
no per-chain marginal fallback here — the slope objective ridge plus the line-search
globalisation keep the fit finite and on the CPU penalised MLE, and a genuinely
degenerate fit would still surface as a non-finite imputation caught by the
backend's end-of-sweep guard. Matches the CPU reference distributionally at the
GPU/FP32 tolerance tier. All randomness flows through the passed generator.
"""

from __future__ import annotations

from pystatistics.core.exceptions import ValidationError

from pystatistics.mice.backends._gpu_glm_prior import slope_prior_precision_t
from pystatistics.mice.backends._gpu_linreg import discrete_glm_compute_dtype
from pystatistics.mice.backends._gpu_spd import apply_inv_factor_T, solve_spd

# Relative ridge on the observed Hessian (matches the other GPU GLM methods).
_RIDGE = 1e-5
_MAX_NEWTON_ITER = 100
_NEWTON_TOL = 1e-8
# FP32 floor for the step tolerance (see batched_polr_newton / polyreg precedent).
_NEWTON_TOL_FP32 = 1e-5
_PROB_FLOOR = 1e-12
# Backtracking line-search budget for the damped Newton step. The full Newton
# step is halved until the penalised NLL decreases per chain; 50 halvings reach
# a step of ~1e-15, well past any useful progress, so a chain still not
# decreasing there is at a degenerate stall and is frozen with finite params.
_MAX_BACKTRACK = 50
# Levenberg-Marquardt escalation budget for the Hessian-modified Newton solve.
# Starting from the base ridge (~1e-5 relative), ×10 per try reaches ~1e7, far
# above any indefinite eigenvalue magnitude seen in practice (~1e2-1e3), so the
# factored matrix is positive definite within a handful of tries.
_MAX_LM_TRIES = 14


def _pd_cholesky(H, base_diag, eye, *, return_escalated=False):
    """Lower Cholesky of a Hessian made positive definite by per-chain
    Levenberg-Marquardt damping, batched over the leading dim.

    The proportional-odds NLL is convex in the natural thresholds but the fit
    runs in the RAW (log-gap) parameterization, where it is NON-convex — so the
    observed Hessian is routinely INDEFINITE away from the optimum (negative
    eigenvalues of magnitude ~1e2 are common on imbalanced ordinals). A fixed
    tiny ridge cannot factor that: ``cholesky_ex`` returns a non-finite factor,
    which stalls the step and poisons the posterior-draw factor. This was the
    issue #8 NaN collapse on CUDA, where ``cholesky_ex`` surfaces the indefinite
    matrix as non-finite (CPU LAPACK happened to return finite garbage that
    limped along).

    Each chain's damping ``mu`` starts at ``base_diag`` (plus a tiny FP-rounding
    jitter) and is multiplied by 10 until ``H + mu*I`` factors (``info == 0`` and
    finite) — a true descent direction. Near the optimum the Hessian is positive
    definite, ``mu`` stays at the base on the first try, and the step is full
    Newton and the factor is the true observed information used for the vcov
    draw — so well-conditioned fits (and the #5/#6/#7 vcov) are unchanged. A
    chain that never reaches PD keeps its last (non-finite) factor, which
    propagates to the imputation and trips the backend's non-finite guard.

    With ``return_escalated=True`` it also returns the (m,) mask of chains that
    did NOT factor on the first try (damped above the base, or never PD), for
    callers that refactor those chains another way (logreg's host-FP64
    recompute). The factor itself is identical either way."""
    import torch

    m = H.shape[0]
    Hs = 0.5 * (H + H.transpose(1, 2))
    diag = torch.diagonal(Hs, dim1=1, dim2=2)
    jitter = diag.mean(dim=1).clamp_min(1.0) * 1e-8                # (m,) FP floor
    mu = base_diag + jitter                                       # (m,)
    done = torch.zeros(m, dtype=torch.bool, device=H.device)
    L_out = torch.zeros_like(Hs)
    L_last = L_out
    first_ok = None
    for _ in range(_MAX_LM_TRIES):
        L_try, info = torch.linalg.cholesky_ex(Hs + mu[:, None, None] * eye)
        ok = (info == 0) & torch.isfinite(L_try).flatten(1).all(dim=1)
        newly = (~done) & ok
        L_out = torch.where(newly[:, None, None], L_try, L_out)
        done = done | newly
        L_last = L_try
        if first_ok is None:
            first_ok = ok
        if bool(done.all()):
            break
        mu = torch.where(done, mu, mu * 10.0)
    # Chains that never reached PD keep their last factor (non-finite -> guard).
    L = torch.where(done[:, None, None], L_out, L_last)
    if return_escalated:
        return L, ~first_ok
    return L


# Upper clamp on the raw log-gap parameters before ``exp`` in the raw->threshold
# transform. In FP32 ``exp`` overflows to +inf at ~88.7 (ln of the float32 max);
# the autograd backward through an overflowed ``exp`` then yields inf/NaN in the
# gradient, which is unrecoverable (the line search's ``f1 <= f0`` is always
# False under NaN). A near-empty *intermediate* category (e.g. 2 obs in 4000)
# wants a large threshold gap, and an ill-conditioned Newton step under FP32
# (notably the device cholesky on CUDA) can transiently push a log-gap past the
# overflow edge. Clamping at 50 keeps every gap finite (``exp(50)`` ~ 5e21, and
# the cumulative sum over the K-1 thresholds stays far below the FP32 max even
# for large K) while sitting an order of magnitude above any log-gap a real fit
# reaches (~5), so it never binds at a legitimate optimum — the GPU fit still
# matches the CPU penalised MLE. Above the clamp the ``exp`` gradient is zero,
# which damps the overshoot instead of exploding it.
_LOG_GAP_CLAMP = 50.0


def _raw_to_alpha(raw):
    """raw (m, K-1) -> ordered thresholds (m, K-1), autograd-friendly.
    ``increments = [raw_0, exp(raw_1), ...]``; ``alpha = cumsum(increments)``.
    The log-gaps are clamped at ``_LOG_GAP_CLAMP`` before ``exp`` so a transient
    FP32 overshoot cannot overflow to inf/NaN (see the constant's note); the
    clamp sits far above any real fit, so it never binds at the optimum."""
    import torch

    inc = torch.cat([raw[:, :1], raw[:, 1:].clamp(max=_LOG_GAP_CLAMP).exp()], dim=1)
    return torch.cumsum(inc, dim=1)


def _raw_to_natural_jacobian(raw, P):
    """Batched raw->natural threshold Jacobian ``d[alpha, beta] / d[raw, beta]``,
    shape (m, P, P). Mirrors ``ordinal._information.raw_to_natural_jacobian`` (the
    CPU delta-method transform) batched over the m chains, so the GPU draw uses the
    same natural-coordinate covariance as the CPU ``polr`` and ``MASS::polr``.

    With ``alpha_0 = raw_0`` and ``alpha_j = alpha_{j-1} + exp(raw_j)``:
    ``d(alpha_j)/d(raw_0) = 1`` for all thresholds j (column 0), and
    ``d(alpha_j)/d(raw_k) = exp(raw_k)`` for ``j >= k`` (k >= 1), else 0. The slope
    block is the identity and the threshold/slope cross-blocks are zero."""
    import torch

    m, knr = raw.shape
    jac = torch.eye(P, dtype=raw.dtype, device=raw.device).expand(m, P, P).clone()
    idx = torch.arange(knr, device=raw.device)
    lower = (idx[:, None] >= idx[None, :]).to(raw.dtype)            # (knr, knr) j>=k
    block = lower[None] * raw.exp()[:, None, :]                    # col k = exp(raw_k), j>=k
    block[:, :, 0] = 1.0                                            # col 0: all-ones (alpha_0=raw_0)
    jac[:, :knr, :knr] = block
    return jac


def _cat_logprobs(alpha, eta, K):
    """Cumulative-logit category log-probs. ``alpha`` (m, K-1), ``eta`` (m, n) ->
    (m, n, K). ``P(Y=j) = sigmoid(alpha_j - eta) - sigmoid(alpha_{j-1} - eta)`` with
    the j=0 / j=K-1 boundaries differenced against 0 / 1."""
    import torch

    cum = torch.sigmoid(alpha[:, None, :] - eta[:, :, None])        # (m, n, K-1)
    ones = torch.ones_like(cum[:, :, :1])
    zeros = torch.zeros_like(cum[:, :, :1])
    cum_hi = torch.cat([cum, ones], dim=2)                         # P(Y<=j), j=0..K-1
    cum_lo = torch.cat([zeros, cum], dim=2)                        # P(Y<=j-1)
    return (cum_hi - cum_lo).clamp_min(_PROB_FLOOR).log()


def _nll_per_chain(params, y_obs, X_obs, K, slope_ridge):
    """Per-chain penalised NLL, shape (m,). ``params`` (m, (K-1)+q).

    ``slope_ridge`` (m, q) is the per-chain, per-slope objective ridge. The
    penalty ``0.5 * sum_c lambda_mc * beta_mc^2`` is added on the SLOPES only
    (thresholds unpenalised), mirroring the CPU ``polr`` slope prior in
    ``methods/polr.py`` (``methods/_glm_prior.py``).

    This is the single source of truth for the optimisation objective: the
    Newton gradient/Hessian differentiate its sum (in ``_grad_and_hessian``) and
    the line search compares it per chain, so the damped step is accepted against
    exactly the objective the step minimises. Differentiating the sum contributes
    ``lambda_mc * beta_mc`` to chain ``m``'s gradient and ``lambda_mc`` to its
    beta-block Hessian diagonal, so the slope-penalty curvature flows into the
    observed Hessian (and hence ``L`` / the posterior covariance) via autograd,
    exactly as the penalised CPU fit."""
    import torch

    knr = K - 1
    raw, beta = params[:, :knr], params[:, knr:]
    eta = (X_obs @ beta.unsqueeze(-1)).squeeze(-1)                  # (m, n)
    logp = _cat_logprobs(_raw_to_alpha(raw), eta, K)               # (m, n, K)
    logp_y = torch.gather(logp, 2, y_obs.to(torch.int64).unsqueeze(-1)).squeeze(-1)
    penalty = 0.5 * (slope_ridge * beta * beta).sum(dim=1)         # (m,) slopes only
    return -logp_y.sum(dim=1) + penalty


def _grad_and_hessian(params, y_obs, X_obs, K, slope_ridge):
    """Exact batched gradient (m, P), observed Hessian (m, P, P) and per-chain
    objective ``f0`` (m,) via P+1 backward passes (chains independent -> one
    backward per Hessian row covers all chains). ``slope_ridge`` (m, q) is threaded
    into the penalised NLL so the gradient and Hessian both include the
    objective-ridge curvature. ``f0`` is the same forward pass the gradient
    differentiates, returned (detached) so the line search reuses it instead of
    recomputing ``NLL(params)`` — one fewer objective evaluation per Newton step."""
    import torch

    P = params.shape[1]
    params = params.detach().requires_grad_(True)
    per_chain = _nll_per_chain(params, y_obs, X_obs, K, slope_ridge)  # (m,)
    g = torch.autograd.grad(per_chain.sum(), params, create_graph=True)[0]
    rows = [
        torch.autograd.grad(g[:, d].sum(), params, retain_graph=(d < P - 1))[0]
        for d in range(P)
    ]
    return g.detach(), torch.stack(rows, dim=1).detach(), per_chain.detach()


def _starting_raw(y_obs, K):
    """Empirical-proportion raw thresholds, shared across chains (the observed
    target is identical per chain). Reuses the CPU starting-value helper so the
    GPU fit starts exactly where the CPU fit does."""
    import numpy as np
    from pystatistics.ordinal._solver import _compute_starting_values
    from pystatistics.regression.families import LogitLink

    y_codes = y_obs[0].detach().to("cpu").numpy().astype(np.intp)
    raw = _compute_starting_values(y_codes, int(K), LogitLink(), 0)  # p=0 -> raw only
    return raw[: K - 1]


def _backtracking_step(params, delta, gdotdelta, f0, y_obs, X_obs, K, slope_ridge, frozen):
    """Per-chain backtracking line-search scale for the Newton step ``delta``.

    Returns ``step`` (m,): a per-chain scale for which
    ``NLL(params - step*delta) <= NLL(params)`` (a small relative slack absorbs
    floating-point noise at the full step near convergence). ``frozen`` chains
    (already converged) are not searched — their step is held at 1 and ignored by
    the caller. ``f0`` (m,) is ``NLL(params)`` (reused from ``_grad_and_hessian``)
    and ``gdotdelta`` (m,) is ``g . delta`` (> 0 for the PD-damped Newton
    direction, so the directional derivative ``phi'(0) = -gdotdelta`` is negative
    — a descent direction).

    This globalises the Newton iteration. A full undamped step overshoots the
    *unpenalised thresholds* into the saturated tail of the cumulative logits on
    imbalanced ordinals (a sparse extreme category), where the gradient vanishes
    and the iterate is stuck at a degenerate |alpha| ~ 1e6 point — the issue #8
    collapse. Requiring a per-chain decrease keeps every step in the basin of the
    finite penalised MLE, matching the CPU L-BFGS-B globalisation.

    Step selection is **safeguarded quadratic interpolation**, not plain halving:
    under (quasi-)separation the full step overshoots by orders of magnitude, so
    halving needs ~12 objective evaluations to reach an acceptable step. Fitting
    the quadratic ``q(t) = f0 + phi'(0) t + c t^2`` through the last trial and
    jumping to its minimiser ``t* = -phi'(0)/(2c)`` (safeguarded to
    ``[0.1, 0.5]*step`` per Nocedal & Wright) reaches it in ~3-4 — a large MPS
    dispatch saving (issue #9) with the *same* acceptance test, so the
    convergence guarantee is unchanged. The model is used only when it is valid
    (finite trial, convex ``c > 0``, descent ``gdotdelta > 0``); otherwise the
    step falls back to halving.

    The accepted trial must also be FINITE: under a near-empty intermediate
    category an ill-conditioned step can produce a non-finite trial objective,
    and ``NaN <= f0`` is always False — so a NaN-blind search would shrink the
    step yet never accept, then commit ``step*NaN`` and poison the fit. Requiring
    ``isfinite(f1)`` rejects such trials. Evaluated without autograd.

    The slack is DTYPE-AWARE — the logreg 6.1.2 lesson, shared by every
    penalised-NLL line search in this backend: descent must be judged against
    the objective's own evaluation noise, and in fp32 at survey n the NLL
    sum's rounding error dwarfs the fp64-appropriate ``1e-8`` (measured on the
    polyreg twin on MPS at n=50k: noise sd ~8e-6 vs slack ~5e-7). With the
    fixed slack, near-converged chains rejected truly-descending full steps on
    pure noise (measured here: 13 of 36 full-step rejections on an n=50k
    ordered fixture were of steps fp64 confirms descend; zero after), each
    spurious rejection burning extra objective evaluations of this heaviest
    GPU method — and a noise-exhausted budget freezes the chain at a
    pre-convergence iterate. ``100*eps`` of the compute dtype (fp64: keeps
    1e-8) sits above the noise while still rejecting the saturation-overshoot
    increases this search exists to stop."""
    import torch

    with torch.no_grad():
        eps_slack = max(1e-8, 100.0 * torch.finfo(f0.dtype).eps)
        slack = eps_slack * (1.0 + f0.abs())
        phi_prime0 = -gdotdelta                                     # (m,), < 0 for descent
        tiny = torch.finfo(f0.dtype).tiny
        step = torch.ones_like(f0)
        accepted = frozen.clone()
        for _ in range(_MAX_BACKTRACK):
            trial = params - step.unsqueeze(-1) * delta
            f1 = _nll_per_chain(trial, y_obs, X_obs, K, slope_ridge)
            ok = accepted | (torch.isfinite(f1) & (f1 <= f0 + slack))
            if bool(ok.all()):
                break
            # Quadratic-model minimiser for the not-yet-accepted chains.
            c = (f1 - f0 - phi_prime0 * step) / step.clamp_min(tiny).pow(2)
            t_interp = (-phi_prime0) / (2.0 * c).clamp_min(tiny)
            t_safe = t_interp.clamp(min=0.1 * step, max=0.5 * step)
            valid = torch.isfinite(f1) & (c > 0) & (gdotdelta > 0) & torch.isfinite(t_safe)
            t_next = torch.where(valid, t_safe, 0.5 * step)         # halving fallback
            step = torch.where(ok, step, t_next)
            accepted = ok
    return step


def batched_polr_newton(y_obs, X_obs, n_classes):
    """Batched damped Newton in raw coords. ``y_obs`` (m, n_obs) of 0..K-1 ordered
    indices, ``X_obs`` (m, n_obs, q) WITHOUT intercept (thresholds are the
    intercepts). Returns ``(alpha_hat (m, K-1), beta_hat (m, q), raw_hat (m, K-1),
    L)`` — natural thresholds, slopes, the raw thresholds at the optimum (for the
    raw->natural Jacobian), and the Cholesky of the ridged observed Hessian in
    *raw* coords (whose inverse is the raw-coordinate covariance).

    Each Newton step is globalised by a per-chain backtracking line search
    (``_backtracking_step``) so the unpenalised thresholds cannot overshoot into
    saturation under (quasi-)separation — the issue #8 failure mode. Combined
    with the slope objective ridge, the fit reproduces the CPU penalised MLE."""
    import torch

    K = int(n_classes)
    m, n, q = X_obs.shape
    knr = K - 1
    P = knr + q
    dtype, device = X_obs.dtype, X_obs.device

    params = torch.zeros((m, P), dtype=dtype, device=device)
    raw0 = _starting_raw(y_obs, K)
    params[:, :knr] = torch.as_tensor(raw0, dtype=dtype, device=device)

    # mean over predictors of the per-column second moment, sum_i X_ij^2.
    second_moment = (X_obs * X_obs).sum(dim=1).mean(dim=1)          # (m,)
    ridge_diag = _RIDGE * second_moment.clamp_min(1e-12) / max(n, 1)  # Hessian-solve ridge (m,)
    # Objective penalty on the SLOPES, mirroring the CPU ``methods/polr`` fit
    # exactly: the weakly-informative Normal(0, 2.5^2) slope prior on Gelman
    # units (methods/_glm_prior.py; scale-equivariant, separation-safe). It
    # keeps the proportional-odds MLE finite under (quasi-)complete separation;
    # complementary to ``ridge_diag`` above (solve stability only).
    slope_ridge = slope_prior_precision_t(X_obs)                     # (m, q)
    eye = torch.eye(P, dtype=dtype, device=device)

    # FP32 cannot reach the fp64 step tolerance: the damped update stalls at the
    # solve/autograd noise floor (measured ~1e-7-1.5e-6 > 1e-8 on MPS), burning
    # the full 100-iteration budget — each a P+1-backward autograd Hessian, the
    # dominant cost of this heaviest GPU method. Floor it at 1e-5 (~5 iterations
    # on a well-identified fit), far below any statistically material parameter
    # change; the polyreg Newton / multinom solver's documented fp32 floor.
    tol = _NEWTON_TOL if dtype == torch.float64 else max(_NEWTON_TOL, _NEWTON_TOL_FP32)

    converged = torch.zeros(m, dtype=torch.bool, device=device)
    for _ in range(_MAX_NEWTON_ITER):
        g, H, f0 = _grad_and_hessian(params, y_obs, X_obs, K, slope_ridge)
        L = _pd_cholesky(H, ridge_diag, eye)                       # LM-damped, PD
        delta = solve_spd(L, g.unsqueeze(-1)).squeeze(-1)          # (m, P) Newton step
        gdotdelta = (g * delta).sum(dim=1)                         # (m,) > 0 (PD solve)
        step = _backtracking_step(
            params, delta, gdotdelta, f0, y_obs, X_obs, K, slope_ridge, converged
        )
        apply = (~converged).to(dtype) * step                     # frozen -> 0 step
        update = apply.unsqueeze(-1) * delta
        # A near-empty intermediate category makes the threshold Hessian
        # near-singular; an FP32 device solve (notably CUDA cholesky) can then
        # return a non-finite delta. Zero any non-finite update entry so it can
        # never poison ``params`` — that chain simply takes no step this
        # iteration and is re-evaluated from its last finite iterate next time
        # (or freezes via ``small`` below). Complements the finite-trial guard
        # in the line search; together they keep the fit finite regardless of
        # device solve precision.
        update = torch.where(torch.isfinite(update), update, torch.zeros_like(update))
        small = update.abs().amax(dim=1) < tol
        params = params - update                                  # damped, minimise NLL
        converged = converged | (~converged & small)
        if bool(converged.all()):
            break

    g, H, _ = _grad_and_hessian(params, y_obs, X_obs, K, slope_ridge)
    L = _pd_cholesky(H, ridge_diag, eye)
    raw_hat = params[:, :knr]
    return _raw_to_alpha(raw_hat), params[:, knr:], raw_hat, L


def draw_natural_theta(alpha_hat, beta_hat, raw_hat, L, gen):
    """One natural-coordinate posterior draw of ``[alpha, beta]`` per chain,
    ``theta* ~ N([alpha_hat, beta_hat], vcov_natural)`` — matching CPU ``polr`` /
    ``MASS::polr``. Returns (m, P).

    The Hessian is observed in raw coordinates, so the deviation is drawn there
    (``L^{-T} z ~ N(0, H_raw^{-1})``) and mapped to natural coordinates by the
    raw->natural Jacobian (delta method): ``J L^{-T} z ~ N(0, J H_raw^{-1} J^T) =
    vcov_natural``. Drawing in raw coordinates (the pre-fix behaviour) gives the
    wrong between-imputation threshold variance."""
    import torch

    knr = alpha_hat.shape[1]
    m, q = beta_hat.shape
    P = knr + q
    mean = torch.cat([alpha_hat, beta_hat], dim=1)                 # (m, P)
    z = torch.randn((m, P), generator=gen, dtype=L.dtype, device=L.device)
    delta_raw = apply_inv_factor_T(L, z.unsqueeze(-1))             # (m, P, 1)
    jac = _raw_to_natural_jacobian(raw_hat, P)                     # (m, P, P)
    return mean + (jac @ delta_raw).squeeze(-1)


def _sample_categories(probs, gen):
    """Inverse-CDF sample one class per row. probs (m, n, K) -> (m, n) of class
    indices as a float tensor. Clips tiny negatives from a draw whose thresholds
    nudged out of order.

    Fail loud (Rule 1): a row with any NON-FINITE probability yields ``NaN``,
    never a silent category 0. Under NaN probabilities ``(cdf >= u)`` is all-False
    and ``argmax`` would return index 0 — so a genuinely degenerate fit would
    masquerade as valid category-0 imputations and never reach the backend's
    end-of-sweep non-finite guard. Emitting NaN instead lets that guard catch it.
    Finite rows are unaffected (same draw, same RNG consumption)."""
    import torch

    finite_row = torch.isfinite(probs).all(dim=2)                  # (m, n)
    safe = torch.where(finite_row.unsqueeze(2), probs, torch.zeros_like(probs))
    safe = safe.clamp_min(0.0)
    safe = safe / safe.sum(dim=2, keepdim=True).clamp_min(torch.finfo(safe.dtype).tiny)
    cdf = safe.cumsum(dim=2)
    u = torch.rand(
        safe.shape[:2] + (1,), generator=gen, dtype=safe.dtype, device=safe.device
    )
    idx = (cdf >= u).to(torch.int64).argmax(dim=2).to(safe.dtype)  # (m, n) float
    return torch.where(finite_row, idx, torch.full_like(idx, float("nan")))


def gpu_polr_impute(y_obs, X_obs, X_mis, gen, *, donors=None, n_classes=None):
    """Batched proportional-odds imputation (R ``polr``).

    ``y_obs`` (m, n_obs) of 0..K-1 ordered class indices, ``X_obs`` (m, n_obs, q),
    ``X_mis`` (m, n_mis, q); ``n_classes`` = K required (passed by the sweep).
    Returns (m, n_mis) of 0..K-1 indices. ``donors`` is accepted and ignored.

    The fit and posterior draw run in FP64 where the device supports it
    (``discrete_glm_compute_dtype``): the category probabilities are differences
    of cumulative logits ``sigmoid(alpha_j) - sigmoid(alpha_{j-1})`` that underflow
    in FP32 once a near-empty category forces large thresholds (|alpha| ~ 1e2),
    so an FP32 sweep produces grossly wrong ordered proportions (see the helper).
    The sampled indices are returned in the caller's dtype."""
    import torch

    if n_classes is None:
        raise ValidationError("gpu_polr_impute requires n_classes (number of levels)")
    K = int(n_classes)
    knr = K - 1

    out_dtype = X_obs.dtype
    # Upcast to FP64 for the fit+draw where available; MPS has no float64.
    compute_dtype = discrete_glm_compute_dtype(X_obs.device, out_dtype)
    y_obs = y_obs.to(compute_dtype)
    X_obs = X_obs.to(compute_dtype)
    X_mis = X_mis.to(compute_dtype)

    alpha_hat, beta_hat, raw_hat, L = batched_polr_newton(y_obs, X_obs, K)

    theta = draw_natural_theta(alpha_hat, beta_hat, raw_hat, L, gen)
    alpha_s, beta_s = theta[:, :knr], theta[:, knr:]

    eta = (X_mis @ beta_s.unsqueeze(-1)).squeeze(-1)
    probs = _cat_logprobs(alpha_s, eta, K).exp()
    return _sample_categories(probs, gen).to(out_dtype)
