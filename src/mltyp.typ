#import "deps.typ": *
// mltyp — a small scikit-learn style machine-learning library written in
// pure Typst, using only standard library builtins.
//
// Conventions:
//  * A data matrix X is an array of rows, each row an array of numbers.
//  * A label vector y is an array of numbers.
//  * Estimators are dictionaries. Because Typst has no classes, objects are
//    immutable and state is captured in closures. A transformer constructor
//    (e.g. `standard-scaler()`) exposes `fit(x)` returning a fitted object
//    with `transform`/`inverse-transform`, and `fit-transform(x)` returning
//    `(fitted, transformed)`. An estimator constructor (e.g. `ridge(...)`)
//    exposes `fit(x, y)` returning a fitted object with `predict`/`score`.
//    Fitted methods close over their state, so no `self` is passed.

// ----------------------------------------------------------------------------
// Low-level vector / matrix helpers
// ----------------------------------------------------------------------------

#let vec-sum(a) = a.fold(0.0, (acc, v) => acc + v)

#let vec-mean(a) = if a.len() == 0 { 0.0 } else { vec-sum(a) / a.len() }

#let xpow(b, e) = if e == 0 { 1 } else { calc.pow(b, e) }

#let arr-set(a, i, v) = a.slice(0, i) + (v,) + a.slice(i + 1, a.len())

#let vec-dot(a, b) = vec-sum(a.zip(b).map(p => p.at(0) * p.at(1)))

#let vec-norm2(a) = vec-sum(a.map(v => v * v))

#let vec-sub(a, b) = a.zip(b).map(p => p.at(0) - p.at(1))

#let vec-add(a, b) = a.zip(b).map(p => p.at(0) + p.at(1))

#let vec-scale(a, s) = a.map(v => v * s)

// squared Euclidean distance between two equal-length vectors
#let sq-dist(a, b) = vec-norm2(vec-sub(a, b))

// index of the minimum element of an array of numbers
#let argmin-index(distances) = {
  let bi = 0
  for i in range(1, distances.len()) {
    if distances.at(i) < distances.at(bi) {
      bi = i
    }
  }
  bi
}

// assign each row of X to the nearest center; returns a labels array
#let assign-centers(X, centers) = {
  X.map(p => argmin-index(centers.map(c => sq-dist(p, c))))
}

#let vec-op(a, b, f) = a.zip(b).map(p => f(p.at(0), p.at(1)))

#let m-transpose(m) = {
  if m.len() == 0 {
    ()
  } else {
    range(m.at(0).len()).map(j => m.map(row => row.at(j)))
  }
}

// matrix-matrix product: a (n x k) times b (k x m)
#let m-mul(a, b) = {
  let bt = m-transpose(b)
  a.map(row => bt.map(col => vec-dot(row, col)))
}

// matrix-vector product: a (n x k) times v (k)
#let m-vec(a, v) = a.map(row => vec-dot(row, v))

// transpose then multiply: (a^T * v) where v is a vector
#let mt-vec(a, v) = m-transpose(a).map(row => vec-dot(row, v))

#let m-identity(n) = {
  range(n).map(i => range(n).map(j => if i == j { 1 } else { 0 }))
}

#let m-scale(a, s) = a.map(row => vec-scale(row, s))

#let m-add(a, b) = a.enumerate().map(it => vec-add(it.at(1), b.at(it.at(0))))

#let m-sub(a, b) = a.enumerate().map(it => vec-sub(it.at(1), b.at(it.at(0))))

#let as-matrix(x) = {
  if x.len() > 0 and type(x.at(0)) == array { x } else { (x,) }
}

#let col-means(x) = {
  if x.len() == 0 {
    ()
  } else {
    range(x.at(0).len()).map(j => vec-mean(x.map(row => row.at(j))))
  }
}

// ----------------------------------------------------------------------------
// Scoring metrics
// ----------------------------------------------------------------------------

#let mean-squared-error(ytrue, ypred) = {
  let n = ytrue.len()
  vec-sum(ytrue.zip(ypred).map(p => (p.at(0) - p.at(1)) * (p.at(0) - p.at(1)))) / n
}

#let r_squared(ypred, ytrue) = {
  let mu = vec-mean(ytrue)
  let ss-res = vec-sum(ytrue.zip(ypred).map(p => (p.at(0) - p.at(1)) * (p.at(0) - p.at(1))))
  let ss-tot = vec-sum(ytrue.map(v => (v - mu) * (v - mu)))
  if ss-tot == 0 { 0 } else { 1 - ss-res / ss-tot }
}

#let accuracy-score(ypred, ytrue) = {
  let n = ytrue.len()
  ytrue.zip(ypred).filter(p => p.at(0) == p.at(1)).len() / n
}

// Sorted list of the distinct values appearing in `a` (numbers or strings).
#let unique-sorted(a) = {
  let seen = ()
  for v in a {
    if seen.filter(x => x == v).len() == 0 {
      seen += (v,)
    }
  }
  seen.sorted()
}

// Confusion matrix: rows = true classes, columns = predicted classes.
// Returns a matrix (array of rows). `labels` optionally fixes the class order.
#let confusion-matrix(ytrue, ypred, labels: none) = {
  let classes = if labels == none { unique-sorted(ytrue + ypred) } else { labels }
  classes.map(a =>
    classes.map(p =>
      ytrue.zip(ypred).filter(pp => pp.at(0) == a and pp.at(1) == p).len()
    )
  )
}

// Precision / recall curve for a binary classifier, sorted by descending
// score. Returns (precision, recall, thresholds). Like sklearn, a terminal
// point (precision=1, recall=0) is appended.
#let precision-recall-curve(ytrue, proba, pos-label: 1.0) = {
  let n = ytrue.len()
  let np = ytrue.filter(v => v == pos-label).len()
  let asc = range(n).map(i => (proba.at(i), ytrue.at(i))).sorted()
  let ordered = range(n).map(i => asc.at(n - 1 - i))
  let tp = 0
  let fp = 0
  let prec = ()
  let rec = ()
  let thr = ()
  let i = 0
  while i < n {
    let score = ordered.at(i).at(0)
    let j = i
    while j < n and calc.abs(ordered.at(j).at(0) - score) < 1e-12 {
      if ordered.at(j).at(1) == pos-label { tp += 1 } else { fp += 1 }
      j += 1
    }
    thr += (score,)
    prec += (tp / (tp + fp),)
    rec += (tp / np,)
    i = j
  }
  (precision: prec + (1.0,), recall: rec + (0.0,), thresholds: thr)
}

// Area under the ROC curve for a binary classifier (Mann-Whitney U via
// trapezoidal integration over the ranked scores). Range [0, 1].
#let roc-auc-score(ytrue, proba, pos-label: 1.0) = {
  let n = ytrue.len()
  let np = ytrue.filter(v => v == pos-label).len()
  let nn = n - np
  if np == 0 or nn == 0 {
    return 0.0
  }
  let asc = range(n).map(i => (proba.at(i), ytrue.at(i))).sorted()
  let ordered = range(n).map(i => asc.at(n - 1 - i))
  let tp = 0
  let fp = 0
  let prev-fpr = 0.0
  let prev-tpr = 0.0
  let auc = 0.0
  let i = 0
  while i < n {
    let score = ordered.at(i).at(0)
    let j = i
    while j < n and calc.abs(ordered.at(j).at(0) - score) < 1e-12 {
      if ordered.at(j).at(1) == pos-label { tp += 1 } else { fp += 1 }
      j += 1
    }
    let fpr = fp / nn
    let tpr = tp / np
    auc += (tpr + prev-tpr) / 2.0 * (fpr - prev-fpr)
    prev-fpr = fpr
    prev-tpr = tpr
    i = j
  }
  auc
}

// Per-class precision / recall / f1 / support plus macro and weighted
// averages. Returns a dict with a `classes` array and summary entries.
#let classification-report(ytrue, ypred, labels: none) = {
  let classes = if labels == none { unique-sorted(ytrue + ypred) } else { labels }
  let rows = ()
  for c in classes {
    let tp = ytrue.zip(ypred).filter(pp => pp.at(0) == c and pp.at(1) == c).len()
    let fp = ytrue.zip(ypred).filter(pp => pp.at(0) != c and pp.at(1) == c).len()
    let fn = ytrue.zip(ypred).filter(pp => pp.at(0) == c and pp.at(1) != c).len()
    let support = ytrue.filter(v => v == c).len()
    let prec = if tp + fp == 0 { 0.0 } else { tp / (tp + fp) }
    let rec = if tp + fn == 0 { 0.0 } else { tp / (tp + fn) }
    let f1 = if prec + rec == 0 { 0.0 } else { 2 * prec * rec / (prec + rec) }
    rows += ((class: c, precision: prec, recall: rec, f1: f1, support: support),)
  }
  let n = ytrue.len()
  let macro = (
    precision: vec-mean(rows.map(r => r.precision)),
    recall: vec-mean(rows.map(r => r.recall)),
    f1: vec-mean(rows.map(r => r.f1)),
    support: n,
  )
  let w = rows.map(r => r.support / n)
  let weighted = (
    precision: vec-dot(rows.map(r => r.precision), w),
    recall: vec-dot(rows.map(r => r.recall), w),
    f1: vec-dot(rows.map(r => r.f1), w),
    support: n,
  )
  (
    classes: rows,
    accuracy: accuracy-score(ypred, ytrue),
    macro-avg: macro,
    weighted-avg: weighted,
  )
}

// Solve A x = b for a square n x n matrix A via Gaussian elimination with
// partial pivoting. Returns the solution vector x (length n).
#let gauss-solve(A, b) = {
  let n = A.len()
  if n == 0 {
    return ()
  }
  // augmented matrix
  let M = range(n).map(i => A.at(i) + (b.at(i),))

  // forward elimination
  for col in range(n) {
    let pivot = col
    for r in range(col + 1, n) {
      if calc.abs(M.at(r).at(col)) > calc.abs(M.at(pivot).at(col)) {
        pivot = r
      }
    }
    M = arr-set(arr-set(M, col, M.at(pivot)), pivot, M.at(col))
    for r in range(col + 1, n) {
      let f = M.at(r).at(col) / M.at(col).at(col)
      M = arr-set(M, r, M.at(r).enumerate().map(it => {
        let v = it.at(1)
        if it.at(0) == col { 0 } else { v - f * M.at(col).at(it.at(0)) }
      }))
    }
  }

  // back substitution
  let x = range(n).map(v => 0.0)
  for i in range(n) {
    let row = n - 1 - i
    let acc = M.at(row).at(n)
    for j in range(row + 1, n) {
      acc -= M.at(row).at(j) * x.at(j)
    }
    x = arr-set(x, row, acc / M.at(row).at(row))
  }
  x
}

// Ridge-regression closed-form solution (with an explicit bias column).
// X is n x k (augmented with a ones column). Returns weight vector.
#let closed-form-ridge(X, y, alpha) = {
  let k = X.at(0).len()
  let A = m-add(m-mul(m-transpose(X), X), m-scale(m-identity(k), alpha))
  let b = mt-vec(X, y)
  gauss-solve(A, b)
}

// ----------------------------------------------------------------------------
// StandardScaler
// ----------------------------------------------------------------------------

#let standard-scaler() = {
  let fit-impl = (x) => {
    let n = x.len()
    let means = col-means(x)
    let stds = range(x.at(0).len()).map(j => {
      let mu = means.at(j)
      calc.sqrt(vec-sum(x.map(row => (row.at(j) - mu) * (row.at(j) - mu))) / n)
    })
    (
      means: means,
      stds: stds,
      transform: (v) =>
        v.map(row => row.zip(means, stds).map(t => (t.at(0) - t.at(1)) / t.at(2))),
      inverse-transform: (v) =>
        v.map(row => row.zip(means, stds).map(t => t.at(0) * t.at(2) + t.at(1))),
    )
  }
  (
    fit: fit-impl,
    fit-transform: (x) => {
      let f = fit-impl(x)
      (f, (f.transform)(x))
    },
  )
}

// ----------------------------------------------------------------------------
// Quantile / min-max helpers used by the scalers
// ----------------------------------------------------------------------------

// Linear-interpolated quantile (q in [0,1]) of an array `a`.
#let quantile(a, q) = {
  let s = a.sorted()
  let n = s.len()
  let p = q * (n - 1)
  let lo = calc.floor(p)
  let hi = calc.ceil(p)
  if lo == hi {
    s.at(lo)
  } else {
    s.at(lo) + (p - lo) * (s.at(hi) - s.at(lo))
  }
}

#let col-extremes(x, pick) = {
  range(x.at(0).len()).map(j =>
    x.map(row => row.at(j)).fold(x.at(0).at(j), pick)
  )
}

// ----------------------------------------------------------------------------
// MinMaxScaler
// ----------------------------------------------------------------------------

#let min-max-scaler(feature-range: (0.0, 1.0)) = {
  let lo = feature-range.at(0)
  let hi = feature-range.at(1)
  let fit-impl = (x) => {
    let mins = col-extremes(x, calc.min)
    let maxs = col-extremes(x, calc.max)
    (
      mins: mins,
      maxs: maxs,
      transform: (v) =>
        v.map(row =>
          row.zip(mins, maxs).map(t => (t.at(0) - t.at(1)) / (t.at(2) - t.at(1)) * (hi - lo) + lo)
        ),
      inverse-transform: (v) =>
        v.map(row =>
          row.zip(mins, maxs).map(t => (t.at(0) - lo) / (hi - lo) * (t.at(2) - t.at(1)) + t.at(1))
        ),
    )
  }
  (
    fit: fit-impl,
    fit-transform: (x) => {
      let f = fit-impl(x)
      (f, (f.transform)(x))
    },
  )
}

// ----------------------------------------------------------------------------
// RobustScaler
// ----------------------------------------------------------------------------

#let robust-scaler(quantile-range: (0.25, 0.75)) = {
  let qlo = quantile-range.at(0)
  let qhi = quantile-range.at(1)
  let fit-impl = (x) => {
    let n = x.at(0).len()
    let medians = range(n).map(j => quantile(x.map(row => row.at(j)), 0.5))
    let lower = range(n).map(j => quantile(x.map(row => row.at(j)), qlo))
    let upper = range(n).map(j => quantile(x.map(row => row.at(j)), qhi))
    (
      medians: medians,
      lower: lower,
      upper: upper,
      transform: (v) =>
        v.map(row =>
          row.zip(medians, lower, upper).map(t => (t.at(0) - t.at(1)) / (t.at(3) - t.at(2)))
        ),
      inverse-transform: (v) =>
        v.map(row =>
          row.zip(medians, lower, upper).map(t => t.at(0) * (t.at(3) - t.at(2)) + t.at(1))
        ),
    )
  }
  (
    fit: fit-impl,
    fit-transform: (x) => {
      let f = fit-impl(x)
      (f, (f.transform)(x))
    },
  )
}

// ----------------------------------------------------------------------------
// PolynomialFeatures
// ----------------------------------------------------------------------------

// Enumerate all exponent vectors of length `n` with total degree in the
// allowed range, honoring include-bias and interaction-only.
#let poly-exponents(n, degree, include-bias, interaction-only) = {
  // iterative expansion: states are (vector, sum-of-exponents) pairs
  let states = (( (), 0 ),)
  for i in range(n) {
    let next = ()
    for st in states {
      let vec = st.at(0)
      let sum = st.at(1)
      let hi = if interaction-only { calc.min(1, degree - sum) } else { degree - sum }
      for e in range(hi + 1) {
        next += ((vec + (e,), sum + e),)
      }
    }
    states = next
  }
  states.map(st => st.at(0)).filter(vec => {
    let s = vec-sum(vec)
    let keep-sum = s >= (if interaction-only { 1 } else { 0 }) and s <= degree
    let keep-bias = include-bias or s > 0
    keep-sum and keep-bias
  })
}

#let polynomial-features(degree: 2, include-bias: true, interaction-only: false) = {
  let fit-impl = (x) => {
    let exponents = poly-exponents(x.at(0).len(), degree, include-bias, interaction-only)
    (
      degree: degree,
      include-bias: include-bias,
      interaction-only: interaction-only,
      exponents: exponents,
      n-features: exponents.len(),
      transform: (v) =>
        v.map(row =>
          exponents.map(exp =>
            exp.enumerate().map(it => xpow(row.at(it.at(0)), it.at(1))).fold(1, (a, b) => a * b)
          )
        ),
    )
  }
  (
    fit: fit-impl,
    fit-transform: (x) => {
      let f = fit-impl(x)
      (f, (f.transform)(x))
    },
  )
}

// ----------------------------------------------------------------------------
// Gradient-descent helpers for linear models
// ----------------------------------------------------------------------------

#let sigmoid(z) = 1.0 / (1.0 + calc.exp(-z))

// Common gradient-descent core for ridge / lasso / logistic. Operates in raw
// feature space (bias column of ones prepended), so the returned `w` is used
// directly by predict-linear. penalty: "ridge" | "lasso" | "logistic".
#let fit-linear(X, y, alpha, lr, iters, penalty) = {
  let aug = X.map(row => (1,) + row)
  let n = aug.len()
  let k = aug.at(0).len()
  let w = range(k).map(v => 0.0)

  for step in range(iters) {
    // pred = X w  (or sigmoid(X w) for logistic)
    let pred = m-vec(aug, w).map(z => if penalty == "logistic" { sigmoid(z) } else { z })
    // residual = pred - y
    let residual = vec-sub(pred, y)
    // gradient of (1/2n)||residual||^2  =>  (1/n) X^T residual
    let grad = vec-scale(mt-vec(aug, residual), 1.0 / n)
    let wnext = vec-sub(w, vec-scale(grad, lr))

    if penalty == "ridge" {
      // shrink all non-bias weights by the L2 penalty (bias at index 0 is free)
      let shrink = 1 - lr * alpha / n
      wnext = wnext.enumerate().map(it => if it.at(0) == 0 { it.at(1) } else { it.at(1) * shrink })
    } else if penalty == "lasso" {
      // proximal (soft-threshold) step on the non-bias weights
      let th = lr * alpha / n
      wnext = wnext.enumerate().map(it => {
        if it.at(0) == 0 {
          it.at(1)
        } else {
          let v = it.at(1)
          if v > th { v - th } else if v < -th { v + th } else { 0 }
        }
      })
    }
    w = wnext
  }
  w
}

#let predict-linear(w, x) = {
  // x is a single row (without bias) or a matrix; w[0] is the bias
  let Xs = as-matrix(x)
  let aug = Xs.map(row => (1,) + row)
  m-vec(aug, w)
}

// ----------------------------------------------------------------------------
// LinearRegression
// ----------------------------------------------------------------------------

#let linear-regression(alpha: 0.0) = {
  let fit-impl = (x, y) => {
    let xa = x.map(row => (1,) + row)
    let w = closed-form-ridge(xa, y, alpha)
    (
      alpha: alpha,
      coef: w,
      predict: (v) => predict-linear(w, v),
      score: (v, yv) => r_squared(predict-linear(w, v), yv),
    )
  }
  (fit: fit-impl,)
}

// ----------------------------------------------------------------------------
// Ridge (closed form by default, gradient descent optional)
// ----------------------------------------------------------------------------

#let ridge(alpha: 1.0, solver: "closed-form", lr: 0.1, iters: 200) = {
  let fit-impl = (x, y) => {
    let w = {
      if solver == "closed-form" {
        let xa = x.map(row => (1,) + row)
        closed-form-ridge(xa, y, alpha)
      } else {
        fit-linear(x, y, alpha, lr, iters, "ridge")
      }
    }
    (
      alpha: alpha,
      coef: w,
      predict: (v) => predict-linear(w, v),
      score: (v, yv) => r_squared(predict-linear(w, v), yv),
    )
  }
  (fit: fit-impl,)
}

// ----------------------------------------------------------------------------
// Lasso (coordinate descent via proximal gradient / ISTA)
// ----------------------------------------------------------------------------

#let lasso(alpha: 1.0, lr: 0.01, iters: 500) = {
  let fit-impl = (x, y) => {
    let w = fit-linear(x, y, alpha, lr, iters, "lasso")
    (
      alpha: alpha,
      coef: w,
      predict: (v) => predict-linear(w, v),
      score: (v, yv) => r_squared(predict-linear(w, v), yv),
    )
  }
  (fit: fit-impl,)
}

// ----------------------------------------------------------------------------
// LogisticRegression
// ----------------------------------------------------------------------------

#let logistic-regression(alpha: 0.0, lr: 0.1, iters: 300) = {
  let fit-impl = (x, y) => {
    let w = fit-linear(x, y, alpha, lr, iters, "logistic")
    let proba = (v) => {
      let Xs = as-matrix(v)
      let aug = Xs.map(row => (1,) + row)
      m-vec(aug, w).map(z => sigmoid(z))
    }
    (
      alpha: alpha,
      coef: w,
      predict-proba: proba,
      predict: (v) => proba(v).map(p => if p >= 0.5 { 1 } else { 0 }),
      score: (v, yv) => accuracy-score(proba(v).map(p => if p >= 0.5 { 1 } else { 0 }), yv),
    )
  }
  (fit: fit-impl,)
}

// ----------------------------------------------------------------------------
// Gaussian Naive Bayes
// ----------------------------------------------------------------------------

#let gaussian-naive-bayes(var-smoothing: 1e-9) = {
  let fit-impl = (x, y) => {
    let classes = unique-sorted(y)
    let stats = classes.map(c => {
      let idx = y.enumerate().filter(it => it.at(1) == c).map(it => it.at(0))
      let cx = idx.map(i => x.at(i))
      let cnt = idx.len()
      let means = col-means(cx)
      let vars = range(x.at(0).len()).map(j => {
        let mu = means.at(j)
        vec-sum(cx.map(row => (row.at(j) - mu) * (row.at(j) - mu))) / cnt
      })
      (class: c, prior: cnt / y.len(), means: means, vars: vars)
    })
    let log-posterior = (row, st) => {
      let acc = calc.log(st.prior)
      for j in range(row.len()) {
        let var = st.vars.at(j) + var-smoothing
        let mu = st.means.at(j)
        acc += -0.5 * calc.log(2 * calc.pi * var) - (row.at(j) - mu) * (row.at(j) - mu) / (2 * var)
      }
      acc
    }
    let proba = (v) => {
      let Xs = as-matrix(v)
      Xs.map(row => {
        let logs = stats.map(st => log-posterior(row, st))
        let mx = logs.fold(-1e300, calc.max)
        let exps = logs.map(l => calc.exp(l - mx))
        let total = vec-sum(exps)
        exps.map(e => e / total)
      })
    }
    let predict = (v) => {
      let Xs = as-matrix(v)
      Xs.map(row => {
        let logs = stats.map(st => log-posterior(row, st))
        let best = 0
        for k in range(1, logs.len()) {
          if logs.at(k) > logs.at(best) { best = k }
        }
        stats.at(best).class
      })
    }
    (
      classes: classes,
      stats: stats,
      predict-proba: proba,
      predict: predict,
      score: (v, yv) => accuracy-score(predict(v), yv),
    )
  }
  (fit: fit-impl,)
}

// ----------------------------------------------------------------------------
// Pipelines
// ----------------------------------------------------------------------------

#let make-pipeline(steps) = {
  let transforms = steps.slice(0, steps.len() - 1)
  let estimator = steps.at(steps.len() - 1)
  let fit-impl = (x, y) => {
    let xt = x
    let fitted-transforms = ()
    for t in transforms {
      let f = (t.fit)(xt)
      fitted-transforms += (f,)
      xt = (f.transform)(xt)
    }
    let fe = (estimator.fit)(xt, y)
    (
      steps: steps,
      fitted-transforms: fitted-transforms,
      fitted-estimator: fe,
      predict: (v) => {
        let xa = v
        for tf in fitted-transforms {
          xa = (tf.transform)(xa)
        }
        (fe.predict)(xa)
      },
      score: (v, yv) => {
        let xa = v
        for tf in fitted-transforms {
          xa = (tf.transform)(xa)
        }
        (fe.score)(xa, yv)
      },
    )
  }
  (fit: fit-impl,)
}

// ----------------------------------------------------------------------------
// Model selection: shuffling, train/test split, KFold
//
// Randomness is provided by a suiji rng object.
// Conventions:
//  * Functions that *require* randomness take the rng as their FIRST
//    positional argument: shuffle-indices(rng, n), shuffle(rng, a).
//  * Functions where randomness is *optional* (they have a `shuffle:` flag)
//    take the rng as a named argument `rng:` instead of positionally.
//  * Any function that consumes an rng returns it back as the FIRST element
//    of a tuple: (new-rng, result). Callers thread that rng onward.
// ----------------------------------------------------------------------------

// Shuffle the integers 0..n-1. Returns (new-rng, indices).
#let shuffle-indices(rng, n) = {
  let (rng, idx) = suiji.shuffle-f(rng, range(n))
  (rng, idx)
}

// Shuffle an array. Returns (new-rng, shuffled).
#let shuffle(rng, a) = {
  let (rng, res) = suiji.shuffle-f(rng, a)
  (rng, res)
}

// Split X and y into train and test portions.
// Returns (new-rng, (train-x, train-y, test-x, test-y)).
#let train-test-split(X, y, test-size: 0.25, shuffle: true, rng: none) = {
  let r = rng
  if shuffle and r == none {
    r = suiji.gen-rng-f(0)
  }
  let n = X.len()
  let idx = range(n)
  if shuffle {
    (r, idx) = suiji.shuffle-f(r, idx)
  }
  let ntest = calc.floor(n * test-size)
  let ntrain = n - ntest
  let train-idx = idx.slice(0, ntrain)
  let test-idx = idx.slice(ntrain, n)
  (
    r,
    (
      train-x: train-idx.map(i => X.at(i)),
      train-y: train-idx.map(i => y.at(i)),
      test-x: test-idx.map(i => X.at(i)),
      test-y: test-idx.map(i => y.at(i)),
    ),
  )
}

// Split n samples into `splits` roughly equal folds (round-robin assignment).
// Returns (new-rng, folds), where folds is an array of `splits` dicts, each
// with (train-idx, test-idx).
#let k-fold(n, splits: 5, shuffle: false, rng: none) = {
  let r = rng
  if shuffle and r == none {
    r = suiji.gen-rng-f(0)
  }
  let idx = range(n)
  if shuffle {
    (r, idx) = suiji.shuffle-f(r, idx)
  }
  let folds = range(splits).map(f => {
    let test-idx = ()
    let train-idx = ()
    for i in range(n) {
      if calc.rem(i, splits) == f {
        test-idx += (idx.at(i),)
      } else {
        train-idx += (idx.at(i),)
      }
    }
    (train-idx: train-idx, test-idx: test-idx)
  })
  (r, folds)
}

// Cartesian product of parameter lists. `grid` is an array of (name, values)
// pairs; returns an array of dicts, one per combination.
#let cartesian(grid) = {
  let combos = ((),)
  for (name, values) in grid {
    let next = ()
    for combo in combos {
      for v in values {
        next += (combo + ((name, v),),)
      }
    }
    combos = next
  }
  combos.map(pairs => {
    let d = (:)
    for (k, v) in pairs {
      d.insert(k, v)
    }
    d
  })
}

// Out-of-fold predictions via K-fold cross-validation.
// `model` is an estimator constructor (a dict with `fit`). Returns
// (new-rng, preds), where preds is aligned with the original X/y order.
#let cross-val-predict(model, X, y, splits: 5, shuffle: false, rng: none) = {
  let (r, folds) = k-fold(X.len(), splits: splits, shuffle: shuffle, rng: rng)
  let preds = range(X.len()).map(v => 0.0)
  for fold in folds {
    let mx = (model.fit)(fold.train-idx.map(i => X.at(i)), fold.train-idx.map(i => y.at(i)))
    let p = (mx.predict)(fold.test-idx.map(i => X.at(i)))
    for k in range(fold.test-idx.len()) {
      preds = arr-set(preds, fold.test-idx.at(k), p.at(k))
    }
  }
  (r, preds)
}

// Exhaustive grid search over a parameter grid, scoring each combination with
// K-fold cross-validation. `build-model` is a function taking a params dict and
// returning an estimator constructor, e.g. `(p) => ridge(alpha: p.at("alpha"))`.
// Returns (new-rng, (best-params, best-score, results)).
#let grid-search-cv(build-model, param-grid, X, y, splits: 5, shuffle: false, rng: none, score-fn: none) = {
  let (r, folds) = k-fold(X.len(), splits: splits, shuffle: shuffle, rng: rng)
  let grid = ()
  for (name, values) in param-grid {
    grid += ((name, values),)
  }
  let combos = cartesian(grid)
  let results = ()
  for combo in combos {
    let model = build-model(combo)
    let scores = folds.map(fold => {
      let mx = (model.fit)(fold.train-idx.map(i => X.at(i)), fold.train-idx.map(i => y.at(i)))
      if score-fn == none {
        (mx.score)(fold.test-idx.map(i => X.at(i)), fold.test-idx.map(i => y.at(i)))
      } else {
        (score-fn)((mx.predict)(fold.test-idx.map(i => X.at(i))), fold.test-idx.map(i => y.at(i)))
      }
    })
    results += ((params: combo, mean-score: vec-mean(scores), scores: scores),)
  }
  let best = results.at(0)
  for res in results {
    if res.mean-score > best.mean-score {
      best = res
    }
  }
  (r, (best-params: best.params, best-score: best.mean-score, results: results))
}

// ----------------------------------------------------------------------------
// Clustering
// ----------------------------------------------------------------------------

// Within-cluster sum of squares (k-means inertia / WCSS).
#let wcss(X, labels, centers) = {
  let sum = 0.0
  for i in range(X.len()) {
    sum += sq-dist(X.at(i), centers.at(labels.at(i)))
  }
  sum
}

// Mean silhouette score over all samples (range -1..1).
#let silhouette-score(X, labels) = {
  let n = X.len()
  let scores = ()
  for i in range(n) {
    let li = labels.at(i)
    let same = ()
    for j in range(n) {
      if j != i and labels.at(j) == li {
        same += (sq-dist(X.at(i), X.at(j)),)
      }
    }
    let a = if same.len() > 0 { vec-mean(same) } else { 0.0 }
    let classes = unique-sorted(labels)
    let b = 1e300
    for c in classes {
      if c != li {
        let d = ()
        for j in range(n) {
          if labels.at(j) == c {
            d += (sq-dist(X.at(i), X.at(j)),)
          }
        }
        if d.len() > 0 {
          b = calc.min(b, vec-mean(d))
        }
      }
    }
    if b == 1e300 {
      b = 0.0
    }
    let denom = calc.max(a, b)
    let s = if denom == 0 { 0.0 } else { (b - a) / denom }
    scores += (s,)
  }
  vec-mean(scores)
}

// k-means++ center seeding. Returns (new-rng, initial-centers).
#let kmeans-plus-plus(rng, X, k) = {
  let r = rng
  let tmp = suiji.choice-f(r, range(X.len()))
  r = tmp.at(0)
  let centers = (X.at(tmp.at(1)),)
  for _ in range(1, k) {
    let d2 = X.map(p => {
      let best = 1e300
      for c in centers {
        best = calc.min(best, sq-dist(p, c))
      }
      best
    })
    let total = vec-sum(d2)
    if total == 0 {
      total = 1
    }
    let tmp = suiji.uniform-f(r, low: 0.0, high: total)
    r = tmp.at(0)
    let u = tmp.at(1)
    let acc = 0.0
    let pick = d2.len() - 1
    for i in range(d2.len()) {
      acc += d2.at(i)
      if acc >= u {
        pick = i
        break
      }
    }
    centers += (X.at(pick),)
  }
  (r, centers)
}

// k-means clustering. Returns (new-rng, fitted), where fitted exposes:
//   centers, labels, inertia (WCSS), n-iters, predict (single row), score.
#let k-means(X, k, iters: 300, tol: 1e-4, init: "k-means++", rng: none) = {
  let r = rng
  if r == none {
    r = suiji.gen-rng-f(0)
  }
  let centers = {
    if init == "k-means++" {
      let (r2, c) = kmeans-plus-plus(r, X, k)
      r = r2
      c
    } else {
      let (r2, ids) = suiji.shuffle-f(r, range(X.len()))
      r = r2
      ids.slice(0, k).map(i => X.at(i))
    }
  }
  let n = X.len()
  let labels = range(n).map(v => 0)
  let used = 0
  while used < iters {
    let new-labels = assign-centers(X, centers)
    let new-centers = range(k).map(c => {
      let pts = ()
      for i in range(n) {
        if new-labels.at(i) == c {
          pts += (X.at(i),)
        }
      }
      if pts.len() == 0 {
        centers.at(c)
      } else {
        col-means(pts)
      }
    })
    let changed = 0
    for i in range(n) {
      if new-labels.at(i) != labels.at(i) {
        changed += 1
      }
    }
    centers = new-centers
    labels = new-labels
    used += 1
    if changed == 0 {
      break
    }
  }
  let inertia = wcss(X, labels, centers)
  (
    r,
    (
      centers: centers,
      labels: labels,
      inertia: inertia,
      n-iters: used,
      predict: (v) => argmin-index(centers.map(c => sq-dist(v, c))),
      score: (v) => (-(inertia)),
    ),
  )
}


// Generate synthetic Gaussian blobs. `centers` may be an int (number of
// clusters) or an array of center points. Returns (new-rng, (x, y, centers)).
#let make-blobs(n-samples: 100, n-features: 2, centers: none, cluster-std: 1.0,
    center-box: (-10.0, 10.0), shuffle: true, rng: none) = {
  let r = rng
  if r == none {
    r = suiji.gen-rng-f(0)
  }
  let nfeat = n-features
  let ctrs = ()
  let k = 0
  if type(centers) == int or type(centers) == none {
    k = if type(centers) == int { centers } else { calc.min(3, n-samples) }
    for _ in range(k) {
      let pt = ()
      for _ in range(nfeat) {
        let tmp = suiji.uniform-f(r, low: center-box.at(0), high: center-box.at(1))
        r = tmp.at(0)
        pt += (tmp.at(1),)
      }
      ctrs += (pt,)
    }
  } else if type(centers) == array {
    k = centers.len()
    ctrs = centers
  }
  let stds = {
    if type(cluster-std) == array {
      cluster-std
    } else {
      range(k).map(v => cluster-std)
    }
  }
  let X = ()
  let y = ()
  for _ in range(n-samples) {
    let tmp = suiji.choice-f(r, range(k))
    r = tmp.at(0)
    let c = tmp.at(1)
    let pt = ()
    for j in range(nfeat) {
      let tmp = suiji.normal-f(r, loc: ctrs.at(c).at(j), scale: stds.at(c))
      r = tmp.at(0)
      pt += (tmp.at(1),)
    }
    X += (pt,)
    y += (c,)
  }
  if shuffle {
    (r, X) = suiji.shuffle-f(r, X)
    (r, y) = suiji.shuffle-f(r, y)
  }
  (r, (x: X, y: y, centers: ctrs))
}
