# Contents

* Everything ARMModeling.jl exports: `arm_datadir` and the datasets, `model_summary`, `link`, `lppd`, `psisloo`, `waic`, `notebook_layout`, ….
* DynamicHMC.jl, TransformVariables.jl (`as`, `asℝ`, `asℝ₊`, …), LogDensityProblems.jl and TransformedLogDensities.jl.
* The functions of this package:

  | Function | Does | With CmdStan.jl |
  |:--|:--|:--|
  | `dhmc_sample(model, t)` | samples `model` with transformation `t`; four chains of 1000 draws. `delta`, `init` and `ad` are its main options | `stan(m, Sample(); data)` |
  | `posterior_df(r)` | draws as a DataFrame, one column per parameter element (`mu`, `b.1`, `S.1.2`) | `posterior_df(fit)` |
  | `posterior_df(f, r)` | the same, with the quantities that `f` computes from the parameters | `transformed parameters` and `generated quantities` |
  | `draws_array(r)` | draws × chains × parameter elements | |
  | `dhmc_summary(r)`, `dhmc_summary(post)` | mean, sd, bulk ESS and R̂ | `fit_summary(fit)` |
  | `tree_summary(r)` | acceptance rate, tree depth, divergences | CmdStan's diagnostics |
  | `loglik(f, r)` | pointwise log likelihood, for `lppd`, `psisloo` and `waic` | `log_lik` in `generated quantities` |
  | `OrderedVector(n)` | transformation to an increasing vector | `ordered[n]` |
  | `as_interval(a, b)` | transformation to a number between `a` and `b`, also for `ad = :ReverseDiff` | `<lower=a, upper=b>` |
  | `dhmc_elapsed(r)`, `dhmc_elapsed(post)` | elapsed time of the run | |
  | `compare_with_stan(name, prog, data, post)` | runs the Stan program and compares it with `post`; needs `using CmdStan` | |
