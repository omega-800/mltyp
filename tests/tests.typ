#import "../src/mltyp.typ": standard-scaler, min-max-scaler, robust-scaler, polynomial-features, linear-regression, ridge, lasso, logistic-regression, gaussian-naive-bayes, make-pipeline, train-test-split, k-fold, cross-val-predict, grid-search-cv, confusion-matrix, precision-recall-curve, roc-auc-score, classification-report, shuffle, shuffle-indices, quantile, cartesian, accuracy-score, k-means, kmeans-plus-plus, wcss, silhouette-score, make-blobs, decision-tree-regressor, decision-tree-classifier, random-forest-regressor, ada-boost-regressor, voting-classifier, voting-regressor, stratified-k-fold, random-forest-classifier, k-neighbors-classifier, make-moons, make-iris, make-circles, make-gaussian-quantiles, make-multilabel-classification, make-biclusters, make-checkerboard, unique-sorted
#import "../src/deps.typ": *

// exact linear relationship y = 1 + 3*x1 - 2*x2
#let X = ((1.0, 2.0), (2.0, 3.0), (3.0, 1.0), (4.0, 5.0), (5.0, 4.0), (6.0, 2.0))
#let y = (0.0, 1.0, 8.0, 3.0, 8.0, 15.0)

#let near(a, b, eps: 1e-6) = calc.abs(a - b) < eps

// 1. Linear regression recovers exact coefficients (bias first).
#let lin = (linear-regression().fit)(X, y)
#assert(near(lin.coef.at(0), 1.0))
#assert(near(lin.coef.at(1), 3.0))
#assert(near(lin.coef.at(2), -2.0))
#assert(near((lin.score)(X, y), 1.0, eps: 1e-9))

// 2. StandardScaler -> zero mean, unit std, inverse round-trip.
#let (sc, sX) = (standard-scaler().fit-transform)(X)
#let means = range(sX.at(0).len()).map(j => sX.map(r => r.at(j)).fold(0.0, (a, b) => a + b) / sX.len())
#for j in range(means.len()) {
  assert(near(means.at(j), 0.0, eps: 1e-9))
}
#let back = (sc.inverse-transform)(sX)
#for i in range(X.len()) {
  for j in range(X.at(0).len()) {
    assert(near(back.at(i).at(j), X.at(i).at(j), eps: 1e-9))
  }
}

// 3. PolynomialFeatures degree 2, no bias on row (1,2) -> [x2, x2^2, x1, x1*x2, x1^2]
#let (polyf, px) = (polynomial-features(degree: 2, include-bias: false).fit-transform)(((1.0, 2.0),))
#assert(px.len() == 1)
#let expected = (2.0, 4.0, 1.0, 2.0, 1.0)
#for j in range(expected.len()) {
  assert(near(px.at(0).at(j), expected.at(j)))
}

// 4. Ridge with alpha -> roughly recovers plane.
#let rd = (ridge(alpha: 1e-6, solver: "closed-form").fit)(X, y)
#assert(near(rd.coef.at(0), 1.0, eps: 1e-4))
#assert(near(rd.coef.at(1), 3.0, eps: 1e-3))

// 5. Lasso (gradient) roughly recovers plane.
#let ls = (lasso(alpha: 1e-6, lr: 0.02, iters: 4000).fit)(X, y)
#assert(near((ls.score)(X, y), 1.0, eps: 1e-6))

// 6. Logistic regression: perfectly separable -> accuracy 1 on training.
#let Xc = ((1.0, 2.0), (2.0, 1.0), (2.0, 3.0), (4.0, 2.0), (5.0, 4.0), (3.0, 5.0))
#let yc = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
#let log = (logistic-regression(lr: 0.3, iters: 2000).fit)(Xc, yc)
#assert((log.score)(Xc, yc) == 1.0)
#let proba = (log.predict-proba)(((3.0, 3.0), (5.0, 4.0)))
#for p in proba {
  assert(p > 0.0 and p < 1.0)
}

// 7. Pipeline: scaler + poly (no bias; ridge adds its own) + ridge
#let pipe = (make-pipeline((standard-scaler(), polynomial-features(degree: 2, include-bias: false), ridge(alpha: 1e-6))).fit)(X, y)
#assert(near((pipe.score)(X, y), 1.0, eps: 1e-6))

// 8. MinMaxScaler maps to [0,1] and round-trips.
#let (mm, mmX) = (min-max-scaler().fit-transform)(X)
#for i in range(X.len()) {
  for j in range(X.at(0).len()) {
    assert(mmX.at(i).at(j) >= 0.0 and mmX.at(i).at(j) <= 1.0)
  }
}
#let mmback = (mm.inverse-transform)(mmX)
#for i in range(X.len()) {
  for j in range(X.at(0).len()) {
    assert(near(mmback.at(i).at(j), X.at(i).at(j), eps: 1e-9))
  }
}
// feature-range rescale
#let (mm2f, mm2X) = (min-max-scaler(feature-range: (-1.0, 1.0)).fit-transform)(X)
#for i in range(X.len()) {
  for j in range(X.at(0).len()) {
    assert(mm2X.at(i).at(j) >= -1.0 and mm2X.at(i).at(j) <= 1.0)
  }
}

// 9. RobustScaler centers on median, scale by IQR, round-trips.
#let (rb, rbX) = (robust-scaler().fit-transform)(X)
#for j in range(rb.medians.len()) {
  // transformed column should have median ~ 0
  let med = quantile(rbX.map(r => r.at(j)), 0.5)
  assert(near(med, 0.0, eps: 1e-9))
}
#let rbback = (rb.inverse-transform)(rbX)
#for i in range(X.len()) {
  for j in range(X.at(0).len()) {
    assert(near(rbback.at(i).at(j), X.at(i).at(j), eps: 1e-9))
  }
}

// 10. train-test-split preserves sizes and no leakage.
#let (_, tt) = train-test-split(X, y, test-size: 0.4, shuffle: true, rng: suiji.gen-rng-f(3))
#assert(tt.train-x.len() == 4)
#assert(tt.test-x.len() == 2)
#assert(tt.train-y.len() == 4 and tt.test-y.len() == 2)

// 11. k-fold produces `splits` folds; indices cover 0..n-1 exactly once total.
#let (_, kf) = k-fold(6, splits: 3, shuffle: true, rng: suiji.gen-rng-f(9))
#assert(kf.len() == 3)
#let alltest = ()
#for fold in kf {
  assert(fold.train-idx.len() == 4)
  assert(fold.test-idx.len() == 2)
  alltest += fold.test-idx
}
#assert(alltest.sorted() == range(6))
// train and test never overlap within a fold
#for fold in kf {
  for ti in fold.test-idx {
    for tr in fold.train-idx {
      assert(ti != tr)
    }
  }
}

// 12. Same seed rng gives same permutation; threading rng gives a new one.
#let (_, sh1) = shuffle-indices(suiji.gen-rng-f(5), 6)
#let (_, sh2) = shuffle-indices(suiji.gen-rng-f(5), 6)
#assert(sh1 == sh2)
#assert(sh1.sorted() == range(6))
// shuffling an array of objects
#let (_, arr) = shuffle(suiji.gen-rng-f(2), (10, 20, 30, 40))
#assert(arr.sorted() == (10, 20, 30, 40))
// threading the returned rng should generally change the permutation
#let (r1, shA) = shuffle-indices(suiji.gen-rng-f(5), 10)
#let (_, shB) = shuffle-indices(r1, 10)
#assert(shA != shB)
// rng is the first element of the return tuple
#let (_, tt2) = train-test-split(X, y, test-size: 0.5, shuffle: false, rng: none)
#assert(tt2.train-x.len() == 3 and tt2.test-x.len() == 3)

// 13. Confusion matrix for the logistic dataset.
#let log2 = (logistic-regression(lr: 0.3, iters: 2000).fit)(Xc, yc)
#let cm = confusion-matrix(yc, (log2.predict)(Xc))
#assert(cm.len() == 2 and cm.at(0).len() == 2)
// perfect separation -> diagonal
#assert(cm.at(0).at(0) + cm.at(1).at(1) == Xc.len())

// 14. ROC AUC on a perfect classifier is 1.0; reverse gives 0.0.
#let ya = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
#let pa = (0.1, 0.2, 0.3, 0.8, 0.9, 0.95)
#let pb = (0.95, 0.9, 0.8, 0.3, 0.2, 0.1)
#assert(near(roc-auc-score(ya, pa), 1.0, eps: 1e-9))
#assert(near(roc-auc-score(ya, pb), 0.0, eps: 1e-9))
// ties (all scores equal) -> 0.5
#let pe = (0.5, 0.5, 0.5, 0.5, 0.5, 0.5)
#assert(near(roc-auc-score(ya, pe), 0.5, eps: 1e-9))

// 15. Precision-recall curve: thresholds descending, terminal (1, 0).
#let pr = precision-recall-curve(ya, pa)
#assert(pr.precision.at(pr.precision.len() - 1) == 1.0)
#assert(pr.recall.at(pr.recall.len() - 1) == 0.0)
#assert(pr.precision.len() == pr.recall.len())
// last non-terminal recall should reach 1.0 for a perfect ordering
#assert(near(pr.recall.at(pr.recall.len() - 2), 1.0, eps: 1e-9))

// 16. Classification report consistency.
#let rep = classification-report(yc, (log2.predict)(Xc))
#assert(rep.classes.len() == 2)
#assert(near(rep.accuracy, 1.0, eps: 1e-9))
#let total-support = rep.classes.map(r => r.support).fold(0.0, (a, b) => a + b)
#assert(near(total-support, yc.len(), eps: 1e-9))
#for r in rep.classes {
  assert(near(r.f1, 1.0, eps: 1e-9))
}

// 17. Gaussian naive bayes on separable data.
#let nb = (gaussian-naive-bayes().fit)(Xc, yc)
#assert((nb.score)(Xc, yc) == 1.0)
#assert(nb.classes.sorted() == (0.0, 1.0))
#let nbproba = (nb.predict-proba)(((3.0, 3.0),))
#assert(near(nbproba.at(0).fold(0.0, (a, b) => a + b), 1.0, eps: 1e-9))

// 18. Cross-val-predict returns aligned, valid predictions.
#let (_, cvp) = cross-val-predict(logistic-regression(lr: 0.3, iters: 2000), Xc, yc, splits: 3, shuffle: true, rng: suiji.gen-rng-f(11))
#assert(cvp.len() == Xc.len())
#for v in cvp {
  assert(v == 0.0 or v == 1.0)
}
// out-of-fold accuracy should beat random on separable data
#assert(accuracy-score(cvp, yc) >= 0.5)

// 19. Grid search picks a good param combo and reports results.
#let gsr = (grid-search-cv((p) => logistic-regression(lr: p.at("lr"), iters: p.at("iters")), (lr: (0.1, 0.3), iters: (500, 2000)), Xc, yc, splits: 3, shuffle: true, rng: suiji.gen-rng-f(13))).at(1)
#assert(gsr.results.len() == 4)  // 2 lr x 2 iters
#assert(gsr.best-score >= 0.0 and gsr.best-score <= 1.0)
#assert(gsr.best-params.keys().contains("lr") and gsr.best-params.keys().contains("iters"))

// 20. cartesian product helper produces expected number of combos.
#let combos = cartesian((("alpha", (0.1, 1.0, 10.0)), ("lr", (0.01, 0.1))))
#assert(combos.len() == 6)
#assert(combos.at(0).at("alpha") == 0.1)

= Clustering
// 21. make-blobs produces the requested shape and distinct centers.
#let blobs = (make-blobs(n-samples: 50, n-features: 3, centers: 4, cluster-std: 0.5, rng: suiji.gen-rng-f(21))).at(1)
#assert(blobs.x.len() == 50)
#assert(blobs.x.at(0).len() == 3)
#assert(blobs.y.len() == 50)
#assert(blobs.centers.len() == 4)

// 22. k-means labels and inertia are consistent with wcss.
#let X2 = (make-blobs(n-samples: 60, n-features: 2, centers: 3, cluster-std: 0.6, rng: suiji.gen-rng-f(7))).at(1).x
#let km = (k-means(X2, 3, rng: suiji.gen-rng-f(11))).at(1)
#assert(km.labels.len() == 60)
#assert(km.centers.len() == 3)
#assert(calc.abs(km.inertia - wcss(X2, km.labels, km.centers)) < 1e-9)
#assert(km.inertia >= 0.0)
#assert((km.predict)(X2.at(0)) >= 0 and (km.predict)(X2.at(0)) < 3)

// 23. silhouette score stays within [-1, 1].
#let sil = silhouette-score(X2, km.labels)
#assert(sil >= -1.0 and sil <= 1.0)

// 24. k-means++ returns exactly k centers.
#assert((kmeans-plus-plus(suiji.gen-rng-f(3), X2, 3)).at(1).len() == 3)

== Trees + ensembles
#let y2 = X2.map(row => 1 + 3 * row.at(0) - 2 * row.at(1))
#let yc2 = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
#let Xc2 = ((1.0, 2.0), (2.0, 1.0), (2.0, 3.0), (4.0, 2.0), (5.0, 4.0), (3.0, 5.0))
#let dtc2 = (decision-tree-classifier(max-depth: 6).fit)(Xc2, yc2)
#assert((dtc2.score)(Xc2, yc2) >= 0.5)
#let dtr2 = (decision-tree-regressor(max-depth: 6).fit)(X2, y2)
#assert((dtr2.score)(X2, y2) >= 0.9)
#let rf2 = (random-forest-regressor(n-estimators: 20, rng: suiji.gen-rng-f(3)).fit)(X2, y2)
#assert((rf2.score)(X2, y2) >= 0.8)
#assert(rf2.feature-importances.len() == X2.at(0).len())
#let ab2 = (ada-boost-regressor(n-estimators: 15, rng: suiji.gen-rng-f(5)).fit)(X2, y2)
#assert((ab2.score)(X2, y2) >= 0.5)

== Voting
#let vc2 = (voting-classifier((logistic-regression(lr: 0.2, iters: 800), decision-tree-classifier(max-depth: 5))).fit)(Xc2, yc2)
#assert((vc2.score)(Xc2, yc2) >= 0.5)
#let vr2 = (voting-regressor((ridge(alpha: 0.1), decision-tree-regressor(max-depth: 5))).fit)(X2, y2)
#assert((vr2.score)(X2, y2) >= 0.8)

== Stratified KFold preserves class ratios
#let (_, skf2b) = stratified-k-fold(6, (0, 0, 0, 1, 1, 1), splits: 2)
#assert(skf2b.len() == 2)
#for f in skf2b {
  let n0 = f.test-idx.map(i => (0, 0, 0, 1, 1, 1).at(i)).filter(v => v == 0).len()
  let n1 = f.test-idx.len() - n0
  assert(n0 >= 1 and n1 >= 1)
  assert(f.test-idx.len() + f.train-idx.len() == 6)
  assert(f.test-idx.filter(i => f.train-idx.filter(j => j == i).len() > 0).len() == 0)
}

// 31. make-iris provides the full 150x4 dataset with 3 classes.
#let iris = (make-iris()).at(1)
#assert(iris.data.len() == 150)
#assert(iris.data.at(0).len() == 4)
#assert(iris.target-names.len() == 3)
#assert(unique-sorted(iris.target) == (0, 1, 2))
#assert(iris.target.len() == 150)

// 32. make-moons / make-circles / make-gaussian-quantiles shapes.
#let (_, mo) = make-moons(n-samples: 40, rng: suiji.gen-rng-f(31))
#assert(mo.x.len() == 40 and mo.x.at(0).len() == 2)
#assert(unique-sorted(mo.y) == (0.0, 1.0))
#let (_, c1) = make-circles(n-samples: 40, rng: suiji.gen-rng-f(32))
#assert(c1.x.len() == 40 and unique-sorted(c1.y) == (0.0, 1.0))
#let (_, gq) = make-gaussian-quantiles(n-samples: 30, n-features: 2, n-classes: 3, rng: suiji.gen-rng-f(33))
#assert(gq.x.len() == 30 and unique-sorted(gq.y) == (0, 1, 2))

// 33. make-multilabel-classification: y rows are 0/1 indicators of length n-classes.
#let (_, mlt) = make-multilabel-classification(n-samples: 20, n-features: 5, n-classes: 3, n-labels: 2, rng: suiji.gen-rng-f(34))
#assert(mlt.x.len() == 20 and mlt.x.at(0).len() == 5)
#assert(mlt.y.at(0).len() == 3)
#assert(mlt.y.at(0).all(v => v == 0 or v == 1))

// 34. make-biclusters / make-checkerboard shapes and cluster-group counts.
#let (_, bic) = make-biclusters(shape: (8, 10), n-clusters: 2, rng: suiji.gen-rng-f(35))
#assert(bic.data.len() == 8 and bic.data.at(0).len() == 10)
#assert(bic.rows.len() == 2 and bic.cols.len() == 2)
#assert(bic.rows.at(0).len() + bic.rows.at(1).len() == 8)
#let (_, chk) = make-checkerboard(shape: (8, 10), n-clusters: 2, rng: suiji.gen-rng-f(36))
#assert(chk.data.len() == 8 and chk.cols.len() == 2)

// 35. random-forest-classifier and k-neighbors-classifier on iris.
#let (_, isp) = train-test-split(iris.data, iris.target, test-size: 0.4, rng: suiji.gen-rng-f(37))
#let rfc = (random-forest-classifier(n-estimators: 20, max-depth: 4, rng: suiji.gen-rng-f(38)).fit)(isp.train-x, isp.train-y)
#assert((rfc.score)(isp.test-x, isp.test-y) >= 0.8)
#assert(rfc.n-estimators == 20)
#let knn = (k-neighbors-classifier(n-neighbors: 5, weights: "distance").fit)(isp.train-x, isp.train-y)
#assert((knn.score)(isp.test-x, isp.test-y) >= 0.8)

= All tests passed
