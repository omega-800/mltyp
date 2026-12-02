#import "mltyp.typ": standard-scaler, min-max-scaler, robust-scaler, polynomial-features, linear-regression, ridge, lasso, logistic-regression, gaussian-naive-bayes, make-pipeline, train-test-split, k-fold, cross-val-predict, grid-search-cv, confusion-matrix, precision-recall-curve, roc-auc-score, classification-report, k-means, kmeans-plus-plus, wcss, silhouette-score, make-blobs, r_squared, accuracy-score, mean-squared-error, decision-tree-regressor, decision-tree-classifier, random-forest-regressor, ada-boost-regressor, voting-classifier, voting-regressor, stratified-k-fold, random-forest-classifier, k-neighbors-classifier, make-moons, make-iris, make-circles, make-gaussian-quantiles, make-multilabel-classification, make-biclusters, make-checkerboard
#import "deps.typ": *

= mltyp — demo

#let show-head(label, v) = {
  text(weight: "bold", label) + ": " + repr(v)
}

== Linear regression via normal equations
#let X = ((1.0, 2.0), (2.0, 4.0), (3.0, 5.0), (4.0, 4.0), (5.0, 5.0))
#let y = (7.0, 9.0, 11.0, 13.0, 15.0)
#let lin = (linear-regression().fit)(X, y)
#show-head("lin coef", lin.coef)
#show-head("lin pred", (lin.predict)(((6.0, 5.0), (7.0, 8.0))))
#show-head("lin R2", (lin.score)(X, y))

== Ridge (closed form)
#let rd = (ridge(alpha: 0.5).fit)(X, y)
#show-head("ridge coef", rd.coef)
#show-head("ridge R2", (rd.score)(X, y))

== Lasso (proximal gradient)
#let ls = (lasso(alpha: 0.1, iters: 3000, lr: 0.01).fit)(X, y)
#show-head("lasso coef", ls.coef)
#show-head("lasso R2", (ls.score)(X, y))

== Polynomial features + pipeline
#let poly = polynomial-features(degree: 2, include-bias: false)
#let (polyf, _) = (poly.fit-transform)(((1.0, 2.0), (3.0, 4.0)))
#show-head("poly exponents", polyf.exponents)
#show-head("poly X", (polyf.transform)(((1.0, 2.0), (3.0, 4.0))))

#let pipe = (make-pipeline((standard-scaler(), polynomial-features(degree: 2), ridge(alpha: 0.1))).fit)(X, y)
#show-head("pipe pred", (pipe.predict)(((6.0, 5.0), (7.0, 8.0))))
#show-head("pipe R2", (pipe.score)(X, y))

== Logistic regression
#let Xc = ((1.0, 2.0), (2.0, 1.0), (2.0, 3.0), (4.0, 2.0), (5.0, 4.0), (3.0, 5.0))
#let yc = (0.0, 0.0, 0.0, 1.0, 1.0, 1.0)
#let log = (logistic-regression(lr: 0.3, iters: 2000).fit)(Xc, yc)
#show-head("log coef", log.coef)
#show-head("log proba", (log.predict-proba)(((3.0, 3.0), (5.0, 4.0))))
#show-head("log pred", (log.predict)(Xc))
#show-head("log acc", (log.score)(Xc, yc))

== Scaler round-trip
#let sc = standard-scaler()
#let (scf, sX) = (sc.fit-transform)(X)
#show-head("scaled", sX)
#show-head("inverse", (scf.inverse-transform)(sX))

== MinMax scaler
#let mm = min-max-scaler()
#let (mmf, mmX) = (mm.fit-transform)(X)
#show-head("mm scaled", mmX)
#show-head("mm inverse", (mmf.inverse-transform)(mmX))

== Robust scaler
#let rb = robust-scaler()
#let (rbf, rbX) = (rb.fit-transform)(X)
#show-head("rb scaled", rbX)
#show-head("rb inverse", (rbf.inverse-transform)(rbX))

== Train / test split
#let (_, tt) = train-test-split(X, y, test-size: 0.4, rng: suiji.gen-rng-f(1))
#show-head("train-x", tt.train-x)
#show-head("train-y", tt.train-y)
#show-head("test-x", tt.test-x)
#show-head("test-y", tt.test-y)

== KFold (3 folds on 6 samples)
#let (_, folds) = k-fold(6, splits: 3, shuffle: true, rng: suiji.gen-rng-f(7))
#show-head("kfold", folds)

== Confusion matrix
#let cm = confusion-matrix(yc, (log.predict)(Xc))
#show-head("cm", cm)

== Precision-recall curve
#let pr = precision-recall-curve(yc, (log.predict-proba)(Xc))
#show-head("pr precision", pr.precision)
#show-head("pr recall", pr.recall)

== ROC AUC
#show-head("roc auc", roc-auc-score(yc, (log.predict-proba)(Xc)))

== Classification report
#show-head("report", classification-report(yc, (log.predict)(Xc)))

== Gaussian Naive Bayes
#let nb = (gaussian-naive-bayes().fit)(Xc, yc)
#show-head("nb classes", nb.classes)
#show-head("nb pred", (nb.predict)(Xc))
#show-head("nb proba", (nb.predict-proba)(((3.0, 3.0), (5.0, 4.0))))
#show-head("nb acc", (nb.score)(Xc, yc))

== Cross-val predict
#let (_, cvp) = cross-val-predict(logistic-regression(lr: 0.3, iters: 2000), Xc, yc, splits: 3, shuffle: true, rng: suiji.gen-rng-f(11))
#show-head("cvp", cvp)
#show-head("cvp acc", accuracy-score(cvp, yc))

== Grid search CV
#let gs = (grid-search-cv((p) => logistic-regression(lr: p.at("lr"), iters: p.at("iters")), (lr: (0.1, 0.3), iters: (500, 2000)), Xc, yc, splits: 3, shuffle: true, rng: suiji.gen-rng-f(13))).at(1)
#show-head("gs best-params", gs.best-params)
#show-head("gs best-score", gs.best-score)
== Clustering

#let blobs = (make-blobs(n-samples: 80, n-features: 2, centers: 3, cluster-std: 0.6, rng: suiji.gen-rng-f(7))).at(1)
#let Xb = blobs.x
#let km = (k-means(Xb, 3, rng: suiji.gen-rng-f(11))).at(1)
#show-head("blobs centers", blobs.centers)
#show-head("kmeans centers", km.centers)
#show-head("inertia (WCSS)", km.inertia)
#show-head("wcss()", wcss(Xb, km.labels, km.centers))
#show-head("silhouette", silhouette-score(Xb, km.labels))
#show-head("predict row", (km.predict)((2.0, 3.0)))
#let kpp = (kmeans-plus-plus(suiji.gen-rng-f(3), Xb, 3)).at(1)
#show-head("kmeans++ centers", kpp)

== Trees + ensembles
#let dtc = (decision-tree-classifier(max-depth: 6).fit)(Xc, yc)
#show-head("dtc acc", (dtc.score)(Xc, yc))
#show-head("dtc importances", dtc.feature-importances)

#let dtr = (decision-tree-regressor(max-depth: 6).fit)(X, y)
#show-head("dtr pred", (dtr.predict)(((6.0, 5.0), (7.0, 8.0))))
#show-head("dtr R2", (dtr.score)(X, y))

#let rf = (random-forest-regressor(n-estimators: 20, rng: suiji.gen-rng-f(3)).fit)(X, y)
#show-head("rf R2", (rf.score)(X, y))
#show-head("rf importances", rf.feature-importances)

#let ab = (ada-boost-regressor(n-estimators: 15, rng: suiji.gen-rng-f(5)).fit)(X, y)
#show-head("adaboost R2", (ab.score)(X, y))

== Voting ensembles
#let vc = (voting-classifier((logistic-regression(lr: 0.2, iters: 800), decision-tree-classifier(max-depth: 5))).fit)(Xc, yc)
#show-head("voting-classifier acc", (vc.score)(Xc, yc))

#let vr = (voting-regressor((ridge(alpha: 0.1), decision-tree-regressor(max-depth: 5))).fit)(X, y)
#show-head("voting-regressor R2", (vr.score)(X, y))

== Stratified KFold
#let (_, skf) = stratified-k-fold(8, (0,0,0,0,1,1,1,1), splits: 2)
#show-head("stratified fold0 test", skf.at(0).test-idx)
#show-head("stratified fold0 train", skf.at(0).train-idx)

== Synthetic datasets
#let ir = (make-iris()).at(1)
#show-head("iris shape", (ir.data.len(), ir.data.at(0).len()))
#show-head("iris target-names", ir.target-names)
#let (_, moons) = make-moons(n-samples: 60, noise: 0.1, rng: suiji.gen-rng-f(21))
#show-head("make-moons", (moons.x.len(), moons.y.at(0)))
#let (_, circ) = make-circles(n-samples: 60, factor: 0.5, rng: suiji.gen-rng-f(22))
#show-head("make-circles", (circ.x.len(), circ.y.at(0)))
#let (_, gq) = make-gaussian-quantiles(n-samples: 40, n-features: 2, n-classes: 3, rng: suiji.gen-rng-f(23))
#show-head("make-gaussian-quantiles classes", gq.y.slice(0, 8))
#let (_, ml) = make-multilabel-classification(n-samples: 20, n-features: 6, n-classes: 4, n-labels: 2, rng: suiji.gen-rng-f(24))
#show-head("make-multilabel y[0]", ml.y.at(0))
#let (_, bi) = make-biclusters(shape: (8, 10), n-clusters: 2, rng: suiji.gen-rng-f(25))
#show-head("make-biclusters", (bi.data.len(), bi.data.at(0).len(), bi.rows.len()))
#let (_, cb) = make-checkerboard(shape: (8, 10), n-clusters: 2, rng: suiji.gen-rng-f(26))
#show-head("make-checkerboard", (cb.data.len(), cb.data.at(0).len()))

== Classifiers on iris
#let (_, isplit) = train-test-split(ir.data, ir.target, test-size: 0.4, rng: suiji.gen-rng-f(27))
#let rfc = (random-forest-classifier(n-estimators: 20, max-depth: 4, rng: suiji.gen-rng-f(28)).fit)(isplit.train-x, isplit.train-y)
#show-head("random-forest-classifier acc", (rfc.score)(isplit.test-x, isplit.test-y))
#let knn = (k-neighbors-classifier(n-neighbors: 5, weights: "distance").fit)(isplit.train-x, isplit.train-y)
#show-head("k-neighbors-classifier acc", (knn.score)(isplit.test-x, isplit.test-y))
