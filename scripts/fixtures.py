"""
Эталонные числа для тестов TS-алгоритмов (src/learn/ml/*.ts) — считаются numpy / scipy / sklearn.
Запуск: npm run fixtures  →  tests/fixtures/*.json (коммитятся в репозиторий).
"""
import json
import pathlib

import numpy as np
from scipy import special, stats
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import log_loss, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

OUT = pathlib.Path(__file__).resolve().parent.parent / "tests" / "fixtures"
OUT.mkdir(parents=True, exist_ok=True)


def dump(name, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        raise TypeError(type(o))

    (OUT / f"{name}.json").write_text(json.dumps(obj, default=conv, indent=1, ensure_ascii=False))
    print("✓", name)


def linreg():
    rng = np.random.default_rng(1)
    n = 30
    X = rng.normal(size=(n, 2)) * [1.0, 3.0] + [2.0, -1.0]
    y = 1.5 * X[:, 0] - 0.7 * X[:, 1] + 4 + rng.normal(scale=0.5, size=n)
    lr = LinearRegression().fit(X, y)
    w0, b0 = np.array([0.3, -0.2]), 0.5
    r = X @ w0 + b0 - y
    grad_w = 2 / n * X.T @ r
    grad_b = 2 / n * r.sum()
    # GD — эталонная реализация на numpy
    w, b, eta = w0.copy(), b0, 0.02
    for _ in range(100):
        rr = X @ w + b - y
        w, b = w - eta * 2 / n * X.T @ rr, b - eta * 2 / n * rr.sum()
    A = np.hstack([np.ones((n, 1)), X])
    lam = np.linalg.eigvalsh(2 / n * A.T @ A).max()
    sc = StandardScaler().fit(X)
    pred = lr.predict(X)
    dump("linreg", {
        "X": X, "y": y,
        "normal": {"w": lr.coef_, "b": lr.intercept_},
        "lstsq": np.linalg.lstsq(A, y, rcond=None)[0],
        "w0": w0, "b0": b0,
        "mse0": mean_squared_error(y, X @ w0 + b0),
        "grad_w": grad_w, "grad_b": grad_b,
        "gd": {"lr": eta, "steps": 100, "w": w, "b": b},
        "max_stable_lr": 2 / lam,
        "scaler": {"mu": sc.mean_, "sigma": sc.scale_, "Z0": sc.transform(X)[0]},
        "r2": r2_score(y, pred),
    })


def logreg():
    rng = np.random.default_rng(2)
    n = 40
    X = np.vstack([rng.normal([-1, -1], 1.2, size=(n // 2, 2)), rng.normal([1.2, 0.8], 1.2, size=(n // 2, 2))])
    y = np.r_[np.zeros(n // 2), np.ones(n // 2)]
    w0, b0 = np.array([0.5, -0.3]), 0.1
    z = X @ w0 + b0
    p = special.expit(z)
    lam = 0.1
    # sklearn: C·Σℓ + ½‖w‖²  ⇔  (1/n)Σℓ + (λ/2)‖w‖²  при C = 1/(nλ)
    clf = LogisticRegression(C=1 / (n * lam), tol=1e-12, max_iter=10000).fit(X, y)
    zs = np.array([-800.0, -30.0, -2.5, 0.0, 1e-3, 4.0, 40.0, 800.0])
    dump("logreg", {
        "X": X, "y": y, "w0": w0, "b0": b0,
        "z_samples": zs, "sigmoid": special.expit(zs),
        "loss0": log_loss(y, p),
        "grad_w": X.T @ (p - y) / n, "grad_b": (p - y).mean(),
        "l2": lam, "sk": {"w": clf.coef_[0], "b": clf.intercept_[0]},
    })


def regularization():
    rng = np.random.default_rng(3)
    n = 50
    X = rng.normal(size=(n, 4)) * [1, 2, 0.5, 5]
    X[:, 3] += 0.8 * X[:, 0]  # коррелированные признаки
    y = 3 * X[:, 0] + 0 * X[:, 1] - 2 * X[:, 2] + 0.1 * X[:, 3] + 1 + rng.normal(scale=0.3, size=n)
    out = {"X": X, "y": y, "ridge": [], "lasso": [], "enet": []}
    for a in [0.01, 1.0, 10.0, 100.0]:
        m = Ridge(alpha=a).fit(X, y)
        out["ridge"].append({"alpha": a, "w": m.coef_, "b": m.intercept_})
    for a in [0.01, 0.1, 0.5, 2.0]:
        m = Lasso(alpha=a, tol=1e-12, max_iter=100000).fit(X, y)
        out["lasso"].append({"alpha": a, "w": m.coef_, "b": m.intercept_})
    for a, r in [(0.1, 0.5), (0.5, 0.2), (1.0, 0.8)]:
        m = ElasticNet(alpha=a, l1_ratio=r, tol=1e-12, max_iter=100000).fit(X, y)
        out["enet"].append({"alpha": a, "l1_ratio": r, "w": m.coef_, "b": m.intercept_})
    Xc, yc = X - X.mean(0), y - y.mean()
    out["alpha_max"] = np.abs(Xc.T @ yc).max() / n
    # 2D-геометрия: (w − w*)ᵀA(w − w*) + λ(ρ‖w‖₁ + (1 − ρ)/2‖w‖²); L1 через w = u − v, u, v ≥ 0 (гладкая задача для L-BFGS-B)
    from scipy.optimize import minimize
    A = np.array([[2.0, 0.6], [0.6, 0.8]])
    geo = []
    for ws, lam, rho in [([1.5, 1.0], 1.0, 1.0), ([1.5, 1.0], 3.0, 1.0), ([2.0, -0.4], 0.8, 1.0), ([1.5, 1.0], 2.0, 0.0), ([1.5, 1.0], 2.0, 0.5)]:
        ws = np.array(ws)

        def f(z):
            u, v = z[:2], z[2:]
            w = u - v
            return (w - ws) @ A @ (w - ws) + lam * (rho * (u + v).sum() + (1 - rho) / 2 * w @ w)

        res = minimize(f, np.r_[np.maximum(ws, 0), np.maximum(-ws, 0)], method="L-BFGS-B", bounds=[(0, None)] * 4, options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 10000})
        geo.append({"w_star": ws, "lambda": lam, "rho": rho, "w": res.x[:2] - res.x[2:]})
    out["geo"] = {"A": A, "cases": geo}
    dump("regularization", out)


def basics():
    xs = np.array([2.1, 3.4, 1.9, 2.8, 3.0, 2.2])
    ys = np.array([1, 0, 1, 1, 0, 1, 1])
    shape_cases = [
        ((3, 1), (1, 4)), ((5, 3), (3,)), ((5, 3), (5,)), ((8, 1, 6, 1), (7, 1, 5)), ((32, 1, 5), (4, 5)),
        ((2, 3), (3, 2)), ((), (4, 4)), ((1,), (7,)),
    ]
    bc = []
    for a, b in shape_cases:
        try:
            bc.append({"a": a, "b": b, "out": np.broadcast_shapes(a, b)})
        except ValueError:
            bc.append({"a": a, "b": b, "out": None})
    mm_cases = [((4, 3), (3, 5)), ((3,), (3, 5)), ((4, 3), (3,)), ((3,), (3,)), ((2, 4, 3), (3, 5)),
                ((2, 1, 4, 3), (6, 3, 2)), ((4, 3), (4, 3)), ((10, 2, 3), (3,)), ((3,), (2, 3, 4))]
    mm = []
    for a, b in mm_cases:
        try:
            mm.append({"a": a, "b": b, "out": (np.empty(a) @ np.empty(b)).shape})
        except ValueError:
            mm.append({"a": a, "b": b, "out": None})
    S = np.array([[4.0, 1.0, 0.5], [1.0, 3.0, 0.2], [0.5, 0.2, 1.0]])
    vals, vecs = np.linalg.eigh(S)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]
    for j in range(3):
        if vecs[np.argmax(np.abs(vecs[:, j])), j] < 0:
            vecs[:, j] *= -1
    dump("basics", {
        "bayes": {"prior": 0.01, "sens": 0.95, "spec": 0.9,
                  "post": 0.01 * 0.95 / (0.01 * 0.95 + 0.99 * 0.1)},
        "normal": {"xs": xs, "mu": 2.5, "sigma": 0.6,
                   "loglik": stats.norm.logpdf(xs, 2.5, 0.6).sum(), "pdf1": stats.norm.pdf(2.1, 2.5, 0.6),
                   "mle_mu": stats.norm.fit(xs)[0], "mle_sigma": stats.norm.fit(xs)[1]},
        "bernoulli": {"ys": ys, "p": 0.7, "loglik": stats.bernoulli.logpmf(ys, 0.7).sum()},
        "binom": {"k": 3, "n": 10, "p": 0.25, "pmf": stats.binom.pmf(3, 10, 0.25)},
        "broadcast": bc, "matmul": mm,
        "eig": {"S": S, "values": vals[order], "vectors": vecs},
    })


def metrics():
    from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score,
                                 mean_absolute_error, mean_absolute_percentage_error, precision_score, recall_score,
                                 roc_auc_score, roc_curve)
    from sklearn.utils.class_weight import compute_class_weight
    rng = np.random.default_rng(7)
    n = 40
    y = (rng.random(n) < 0.35).astype(int)
    # скоры с совпадениями (ties), чтобы проверить группировку одинаковых порогов
    scores = np.round(np.clip(0.35 * y + rng.normal(0.4, 0.22, n), 0, 1), 1)
    cls = []
    for t in [0.3, 0.5, 0.7]:
        yp = (scores >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y, yp, labels=[0, 1]).ravel()
        cls.append({"t": t, "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "accuracy": accuracy_score(y, yp), "precision": precision_score(y, yp, zero_division=0),
                    "recall": recall_score(y, yp, zero_division=0), "f1": f1_score(y, yp, zero_division=0),
                    "f2": fbeta_score(y, yp, beta=2, zero_division=0), "f05": fbeta_score(y, yp, beta=0.5, zero_division=0)})
    fpr, tpr, thr = roc_curve(y, scores, drop_intermediate=False)
    assert np.isinf(thr[0])
    # дисбаланс: веса balanced и логрегрессия с class_weight (без штрафа, большой C)
    Xi = np.vstack([rng.normal([0, 0], 1.0, size=(90, 2)), rng.normal([1.5, 1.0], 1.0, size=(10, 2))])
    yi = np.array([0] * 90 + [1] * 10)
    cw = compute_class_weight("balanced", classes=np.array([0, 1]), y=yi)
    lr_plain = LogisticRegression(C=1e10, tol=1e-12, max_iter=10000).fit(Xi, yi)
    lr_bal = LogisticRegression(C=1e10, tol=1e-12, max_iter=10000, class_weight="balanced").fit(Xi, yi)
    # регрессия: с выбросом, нулевым y и отрицательным R²
    yr = rng.normal(5, 2, 15)
    pr = yr + rng.normal(0, 1, 15)
    pr[3] += 8
    y0 = np.array([0.0, 1.0, 2.0, 3.0])
    p0 = np.array([0.1, 1.1, 1.9, 3.0])
    reg = {"y": yr, "p": pr, "mae": mean_absolute_error(yr, pr), "mse": mean_squared_error(yr, pr),
           "rmse": np.sqrt(mean_squared_error(yr, pr)), "mape": mean_absolute_percentage_error(yr, pr), "r2": r2_score(yr, pr),
           "bad_p": np.full(15, yr.mean() + 3), "bad_r2": r2_score(yr, np.full(15, yr.mean() + 3)),
           "y0": y0, "p0": p0, "mape0": mean_absolute_percentage_error(y0, p0)}
    dump("metrics", {
        "y": y, "scores": scores, "cls": cls,
        "roc": {"fpr": fpr, "tpr": tpr, "thresholds": thr[1:]},
        "auc": roc_auc_score(y, scores), "ap": average_precision_score(y, scores),
        "imb": {"X": Xi, "y": yi, "weights": cw,
                "plain": {"w": lr_plain.coef_[0], "b": lr_plain.intercept_[0]},
                "balanced": {"w": lr_bal.coef_[0], "b": lr_bal.intercept_[0]}},
        "reg": reg,
    })


def trees():
    from scipy.stats import entropy as sp_entropy
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
    rng = np.random.default_rng(3)
    counts = [[5, 5], [9, 1], [3, 4, 7], [10, 0]]
    imp = [{"counts": c, "gini": 1 - sum((np.array(c) / sum(c)) ** 2), "entropy": sp_entropy(c, base=2)} for c in counts]
    # классификация 2D: значения с 3 знаками, чтобы не было равных по качеству сплитов
    Xc = np.round(rng.normal(size=(80, 2)) * [1.0, 1.3], 3)
    yc = ((Xc[:, 0] + 0.5 * Xc[:, 1] ** 2 + rng.normal(0, 0.5, 80)) > 0.6).astype(int)
    Xt = np.round(rng.uniform(-2.5, 2.5, size=(200, 2)), 3) + 0.0005   # не попадаем ровно на пороги
    clf = {}
    for crit in ["gini", "entropy"]:
        for depth in [1, 2, 4]:
            m = DecisionTreeClassifier(criterion=crit, max_depth=depth, random_state=0).fit(Xc, yc)
            clf[f"{crit}-{depth}"] = {"pred": m.predict(Xt), "proba": m.predict_proba(Xt)[:, 1],
                                      "root_feature": m.tree_.feature[0], "root_threshold": m.tree_.threshold[0]}
    # регрессия 1D
    xr = np.round(np.sort(rng.uniform(0, 10, 40)), 3)
    yr = np.sin(xr) + rng.normal(0, 0.3, 40)
    xt = np.linspace(0.01, 9.99, 101) + 0.0003
    reg = {}
    for depth in [1, 3]:
        m = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(xr[:, None], yr)
        reg[str(depth)] = {"pred": m.predict(xt[:, None]), "root_threshold": m.tree_.threshold[0]}
    gbr = GradientBoostingRegressor(n_estimators=30, learning_rate=0.3, max_depth=2, random_state=0).fit(xr[:, None], yr)
    staged = list(gbr.staged_predict(xt[:, None]))
    dump("trees", {
        "imp": imp,
        "clf": {"X": Xc, "y": yc, "Xt": Xt, "models": clf},
        "reg": {"x": xr, "y": yr, "xt": xt, "models": reg},
        "gbr": {"lr": 0.3, "depth": 2, "n": 30, "init": yr.mean(), "stage1": staged[0], "stage5": staged[4], "stage30": staged[29]},
    })


def validation():
    from sklearn.model_selection import KFold, StratifiedKFold, TimeSeriesSplit
    from sklearn.preprocessing import PolynomialFeatures
    rng = np.random.default_rng(11)
    kf = [{"n": n, "k": k, "folds": [{"train": tr, "val": va} for tr, va in KFold(k).split(np.zeros(n))]}
          for n, k in [(10, 3), (23, 5), (7, 7)]]
    strat = []
    for y in [rng.integers(0, 2, 30), np.array([1] * 4 + [0] * 17), rng.integers(0, 3, 26), np.array(list("bbaaccabcaabbb"))]:
        enc = {c: i for i, c in enumerate(sorted(set(y.tolist())))}
        yy = np.array([enc[v] for v in y.tolist()])
        strat.append({"y": yy, "k": 3, "folds": [{"train": tr, "val": va} for tr, va in StratifiedKFold(3).split(np.zeros(len(yy)), yy)]})
    tss = [{"n": n, "k": k, "folds": [{"train": tr, "val": va} for tr, va in TimeSeriesSplit(k).split(np.zeros(n))]}
           for n, k in [(12, 3), (20, 4), (17, 5)]]
    x = np.sort(rng.uniform(0, 5, 25))
    y = np.sin(x) + rng.normal(0, 0.2, 25)
    xt = np.linspace(0, 5, 41)
    poly = [{"d": d, "pred": np.polyval(np.polyfit(x, y, d), xt)} for d in [0, 1, 3, 6]]
    pf = [{"p": p, "d": d, "n": PolynomialFeatures(d).fit(np.zeros((1, p))).n_output_features_} for p, d in [(1, 3), (2, 2), (3, 3), (10, 2), (5, 4)]]
    dump("validation", {"kfold": kf, "strat": strat, "tss": tss, "poly": {"x": x, "y": y, "xt": xt, "fits": poly}, "polyfeat": pf})


def classic():
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
    from sklearn.svm import SVC
    from sklearn.cluster import KMeans, DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import TargetEncoder
    from sklearn.datasets import make_blobs, make_moons
    rng = np.random.default_rng(21)
    X = rng.normal(size=(40, 2)); y = (X[:, 0] + 0.5 * X[:, 1] + rng.normal(0, 0.5, 40) > 0).astype(int)
    Q = rng.normal(size=(25, 2))
    knn = [{"k": k, "metric": m, "pred": KNeighborsClassifier(k, p=(1 if m == "l1" else 2)).fit(X, y).predict(Q)}
           for k, m in [(1, "l2"), (3, "l2"), (7, "l1"), (15, "l2")]]
    yr = X[:, 0] ** 2 + rng.normal(0, 0.1, 40)
    knnr = KNeighborsRegressor(5).fit(X, yr).predict(Q)
    svm = []
    Xs, ys = make_blobs(40, centers=[[-1, -1], [1.2, 1]], cluster_std=0.9, random_state=3)
    for C in [0.05, 1.0, 100.0]:
        m = SVC(kernel="linear", C=C, tol=1e-6).fit(Xs, ys)
        svm.append({"kernel": "linear", "C": C, "w": m.coef_[0], "b": m.intercept_[0], "dec": m.decision_function(Q), "nsv": int(m.n_support_.sum())})
    Xm, ym = make_moons(60, noise=0.15, random_state=1)
    m = SVC(kernel="rbf", C=3.0, gamma=1.5, tol=1e-6).fit(Xm, ym)
    svm.append({"kernel": "rbf", "C": 3.0, "gamma": 1.5, "X": Xm, "y": ym, "dec": m.decision_function(Q), "nsv": int(m.n_support_.sum())})
    Xk, _ = make_blobs(90, centers=3, cluster_std=1.1, random_state=5)
    init = Xk[[0, 1, 2]]
    km = KMeans(3, init=init, n_init=1, tol=0, algorithm="lloyd").fit(Xk)
    db = []
    for eps, ms in [(0.3, 5), (0.2, 4), (0.45, 10)]:
        d = DBSCAN(eps=eps, min_samples=ms).fit(Xm)
        core = np.zeros(len(Xm), bool); core[d.core_sample_indices_] = True
        db.append({"eps": eps, "ms": ms, "labels": d.labels_, "core": core.astype(int)})
    Xp = rng.multivariate_normal([1, -2, 0.5], [[3, 1.2, 0.4], [1.2, 1.5, -0.3], [0.4, -0.3, 0.5]], 50)
    p = PCA().fit(Xp)
    cats = np.array(rng.choice(list("abcdefg"), 40, p=[.3, .2, .15, .15, .1, .05, .05]))
    yt = (rng.random(40) < np.where(np.isin(cats, list("abc")), 0.7, 0.3)).astype(int)
    te = TargetEncoder(smooth=4.0, target_type="binary").fit(cats[:, None], yt)
    te_oof = TargetEncoder(smooth=4.0, target_type="binary", cv=5, shuffle=False).fit_transform(cats[:, None], yt)
    dump("classic", {
        "knn": {"X": X, "y": y, "Q": Q, "cases": knn, "yr": yr, "reg5": knnr},
        "svm": {"X": Xs, "y": ys, "Q": Q, "cases": svm},
        "kmeans": {"X": Xk, "init": init, "labels": km.labels_, "centers": km.cluster_centers_, "inertia": km.inertia_, "iters": km.n_iter_},
        "dbscan": {"X": Xm, "cases": db},
        "pca": {"X": Xp, "components": p.components_, "var": p.explained_variance_, "ratio": p.explained_variance_ratio_, "Z": p.transform(Xp)},
        "te": {"cats": cats.tolist(), "y": yt, "smooth": 4.0, "enc": te.transform(cats[:, None])[:, 0], "oof": te_oof[:, 0]},
    })


def nn():
    import warnings
    from scipy.special import softmax as sp_softmax
    from sklearn.metrics import log_loss
    from sklearn.neural_network import MLPClassifier
    from sklearn.neural_network._stochastic_optimizers import AdamOptimizer
    rng = np.random.default_rng(31)
    Z = [rng.normal(0, 3, 4) for _ in range(5)] + [np.array([1000.0, 999.0, -5.0])]
    sm = [{"z": z, "p": sp_softmax(z)} for z in Z]
    yk = rng.integers(0, 3, 20)
    P = sp_softmax(rng.normal(0, 1.5, (20, 3)), axis=1)
    ce = {"y": yk, "P": P, "loss": log_loss(yk, P, labels=[0, 1, 2])}

    acts = {"relu": lambda z: np.maximum(z, 0), "tanh": np.tanh, "logistic": lambda z: 1 / (1 + np.exp(-z))}

    def fwd(Ws, bs, X, act, out):
        A = X
        for l, (W, b) in enumerate(zip(Ws, bs)):
            Zl = A @ W + b
            if l < len(Ws) - 1:
                A = acts[act](Zl)
            elif out == "softmax":
                A = sp_softmax(Zl, axis=1)
            else:
                A = 1 / (1 + np.exp(-Zl))
        return A

    def loss(Ws, bs, X, y, act, out):
        P = fwd(Ws, bs, X, act, out)
        if out == "softmax":
            return -np.mean(np.log(P[np.arange(len(y)), y]))
        p = P[:, 0]
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    nets = []
    for sizes, act, out, ncls in [([2, 5, 3], "relu", "softmax", 3), ([3, 4, 4, 1], "tanh", "sigmoid", 2), ([2, 6, 1], "logistic", "sigmoid", 2)]:
        Ws = [rng.normal(0, 0.8, (a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        bs = [rng.normal(0, 0.3, b) for b in sizes[1:]]
        X = rng.normal(size=(12, sizes[0]))
        y = np.arange(12) % ncls
        rng.shuffle(y)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf = MLPClassifier(hidden_layer_sizes=tuple(sizes[1:-1]), activation=act, max_iter=1).fit(X, y)
        clf.coefs_ = [W.copy() for W in Ws]
        clf.intercepts_ = [b.copy() for b in bs]
        proba = clf.predict_proba(X)
        mine = fwd(Ws, bs, X, act, out)
        check_p = mine if out == "softmax" else np.c_[1 - mine[:, 0], mine[:, 0]]
        assert np.allclose(proba, check_p), "свой forward в numpy != sklearn"
        # численный градиент в numpy: W по слоям построчно, затем b
        flat = [x for W in Ws for x in W.ravel()] + [x for b in bs for x in b]
        def unflat(f):
            k = 0; Wn = []; bn = []
            for W in Ws:
                Wn.append(np.array(f[k:k + W.size]).reshape(W.shape)); k += W.size
            for b in bs:
                bn.append(np.array(f[k:k + b.size])); k += b.size
            return Wn, bn
        h = 1e-6
        grad = []
        for i in range(len(flat)):
            a = list(flat); a[i] += h
            c = list(flat); c[i] -= h
            grad.append((loss(*unflat(a), X, y, act, out) - loss(*unflat(c), X, y, act, out)) / (2 * h))
        nets.append({"sizes": sizes, "act": {"logistic": "sigmoid"}.get(act, act), "out": out, "W": Ws, "b": bs, "X": X, "y": y,
                     "proba": proba, "loss": log_loss(y, proba), "grad": grad})

    # Adam в форме статьи; при eps = 0 совпадает с AdamOptimizer из sklearn
    def adam_path(eps, steps=6, lr=0.1, b1=0.9, b2=0.999):
        p = np.array([1.5, -2.0]); m = np.zeros(2); v = np.zeros(2); out = []
        for t in range(1, steps + 1):
            g = np.array([2 * p[0], 20 * p[1]])
            m = b1 * m + (1 - b1) * g; v = b2 * v + (1 - b2) * g * g
            p = p - lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
            out.append(p.copy())
        return np.array(out)
    sk = [np.array([1.5, -2.0])]
    opt = AdamOptimizer(sk, learning_rate_init=0.1, epsilon=0.0)
    sk_path = []
    for _ in range(6):
        g = np.array([2 * sk[0][0], 20 * sk[0][1]])
        opt.update_params(sk, [g])
        sk_path.append(sk[0].copy())
    assert np.allclose(adam_path(0.0), np.array(sk_path)), "Adam (статья, eps=0) != sklearn AdamOptimizer"
    p = np.array([1.5, -2.0]); buf = np.zeros(2); mom = []
    for _ in range(6):
        g = np.array([2 * p[0], 20 * p[1]])
        buf = 0.9 * buf + g; p = p - 0.02 * buf; mom.append(p.copy())
    dump("nn", {"softmax": sm, "ce": ce, "nets": nets, "adam": adam_path(1e-8), "momentum": mom})


def preprocess():
    from scipy.special import rel_entr
    from scipy.stats import ks_2samp
    from sklearn.impute import MissingIndicator, SimpleImputer
    rng = np.random.default_rng(41)
    X = rng.integers(0, 6, (25, 4)).astype(float)
    X[:, 1] = np.round(rng.normal(10, 3, 25), 2)
    mask = rng.random((25, 4)) < 0.2
    mask[:, 3] = False                     # столбец без пропусков
    Xm = X.copy(); Xm[mask] = np.nan
    Xq = rng.integers(0, 6, (6, 4)).astype(float); Xq[rng.random((6, 4)) < 0.3] = np.nan
    imp = {s: {"stats": SimpleImputer(strategy=s).fit(Xm).statistics_, "out": SimpleImputer(strategy=s, add_indicator=True).fit(Xm).transform(Xq)}
           for s in ["mean", "median", "most_frequent"]}
    mi = MissingIndicator().fit(Xm)
    nan2none = lambda A: [[None if np.isnan(v) else float(v) for v in r] for r in A]
    ref = rng.normal(0, 1, 2000)
    drift = []
    for shift, scale in [(0, 1), (0.25, 1), (0.6, 1.3), (1.2, 0.8)]:
        cur = rng.normal(shift, scale, 1500)
        edges = np.quantile(ref, np.arange(1, 10) / 10)
        p = np.bincount(np.searchsorted(edges, ref, side="left"), minlength=10) / len(ref)
        q = np.bincount(np.searchsorted(edges, cur, side="left"), minlength=10) / len(cur)
        pe, qe = np.maximum(p, 1e-4), np.maximum(q, 1e-4)
        val = float(np.sum((qe - pe) * np.log(qe / pe)))
        assert abs(val - (rel_entr(qe, pe).sum() + rel_entr(pe, qe).sum())) < 1e-12, "PSI = KL(q||p) + KL(p||q)"
        drift.append({"cur": cur, "psi": val, "ks": ks_2samp(ref, cur).statistic, "p": p, "q": q})
    a = rng.integers(0, 8, 30).astype(float); b = rng.integers(2, 10, 25).astype(float)
    dump("preprocess", {"X": nan2none(Xm), "Xq": nan2none(Xq), "imp": imp, "micols": mi.features_, "ref": ref, "drift": drift,
                        "ties": {"a": a, "b": b, "ks": ks_2samp(a, b).statistic}})


def serving():
    import sys
    sys.path.insert(0, str(OUT.parent.parent / "examples" / "fastapi_service"))
    from app import Client
    from pydantic import ValidationError
    G = {"tenure_months": 5, "monthly_fee": 42.5, "support_calls": 4, "tariff": "basic", "region": "north"}
    variants = {
        "tenure_months": ["5", " 7.5 ", True, None, "abc", [1], -1, 600, 600.5, "1e2", ".5", "5.", "", 0],
        "monthly_fee": [None, -1, 0, "12.5", "x", False],
        "support_calls": [4.0, 4.5, "4", "4.0", "4.5", " 4 ", "x", True, None, -1, 1000, 1001, "+3", "1e1"],
        "tariff": [1, "gold", "Basic", "premium", None],
        "region": [5, "", "x" * 40, "x" * 41, "ёжик", None],
    }
    cases = [G, {}, {**G, "x": 1, "a": 2}, {k: v for k, v in G.items() if k != "monthly_fee"},
             {"tenure_months": -3, "tariff": "gold", "extra": True}]
    for k, vs in variants.items():
        cases += [{**G, k: v} for v in vs]
    out = []
    for c in cases:
        try:
            out.append({"payload": c, "ok": True, "value": Client(**c).model_dump()})
        except ValidationError as e:
            out.append({"payload": c, "ok": False, "errors": [{"type": x["type"], "loc": list(x["loc"]), "msg": x["msg"]} for x in e.errors()]})
    dump("serving", {"cases": out})


if __name__ == "__main__":
    basics()
    linreg()
    logreg()
    regularization()
    metrics()
    trees()
    validation()
    classic()
    nn()
    preprocess()
    serving()
