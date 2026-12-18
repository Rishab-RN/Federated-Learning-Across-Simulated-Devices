"""Reference checks, independent predictions and sampling experiments."""
import json
from time import perf_counter

import numpy as np

from gradient_descent_study import save_csv
from .distributed import batches, fedavg, partition, sgd
from .model import loss_gradient, hessian_vector
from .reference import solve


def sandbox(k, eta=.1, h=(1., 4.), centres=(-1., 2.), rounds=200):
    h, u = np.array(h), np.array(centres)
    q = 1-(1-eta*h)**k
    optimum = (h@u)/h.sum()
    predicted = (q@u)/q.sum()
    w = 0.
    for _ in range(rounds):
        local = np.full(len(h), w)
        for _ in range(k):
            local -= eta*h*(local-u)
        w = local.mean()
    return dict(k=k, optimum=optimum, predicted=predicted, measured=w,
                multiplier=1-q.mean(), bias=predicted-optimum)


def sampling(x, y):
    # At W=0 each image gradient is an outer product. Compute its squared
    # norm as the product of squared norms instead of storing n matrices.
    w = np.zeros((x.shape[1], 10))
    g = loss_gradient(x, y, w, .01)[1]
    sigma = .9*np.sum(x*x)/len(x) - np.sum(g*g)
    rng = np.random.default_rng(13)
    for mode in ("replace", "subset"):
        for b in [1, 10, 30, 100]:
            draws = batches(len(y), b, rng, mode)
            errors = []
            for _ in range(500):
                ids = next(draws)
                diff = loss_gradient(x[ids], y[ids], w, .01)[1]-g
                errors.append(np.sum(diff*diff))
            correction = (len(y)-b)/(len(y)-1) if mode == "subset" else 1
            yield dict(mode=mode, batch=b, predicted=sigma*correction/b, measured=np.mean(errors))


def timing(x, y):
    rng = np.random.default_rng(37)
    w = np.zeros((x.shape[1], 10))
    for method in ("gd", "sgd", "fed"):
        records = []
        for n in np.linspace(100, len(y), 5, dtype=int) if len(y)>=500 else [20,40,60,80,100]:
            groups = partition(y[:n], 10, "iid", 7)
            ids = rng.choice(n, 30)
            def update():
                if method == "gd":
                    return loss_gradient(x[:n], y[:n], w, .01)
                if method == "sgd":
                    return sgd(x, y, w, .01, .1, ids)
                return fedavg(x[:n], y[:n], w, .01, .1, groups, rng, 4, 30)
            update()
            times = []
            for _ in range(7):
                start = perf_counter()
                update()
                times.append(perf_counter()-start)
            records.append((n, np.median(times)))
        a, b = np.log(records).T
        d = a-a.mean()
        slope = d@b/(d@d)
        intercept = b.mean()-slope*a.mean()
        se = np.sqrt(np.sum((b-intercept-slope*a)**2)/((len(a)-2)*(d@d)))
        for n, seconds in records:
            yield dict(method=method, n=n, seconds=seconds, slope=slope, intercept=intercept, se=se)


def drift(x, y, w):
    # Second-order prediction of a two-step round minus two pooled steps.
    g = loss_gradient(x, y, w, .01)[1]
    for split in ("iid", "label-skew"):
        groups = partition(y, 10, split, 7)
        cross = -hessian_vector(x, w, g, .01)
        for ids in groups:
            xx, yy = x[ids], y[ids]
            local = loss_gradient(xx, yy, w, .01)[1]
            cross += len(ids)/len(y)*hessian_vector(xx, w, local, .01)
        for eta in (.1, .03, .01):
            central = w-eta*g
            central -= eta*loss_gradient(x, y, central, .01)[1]
            diff = fedavg(x, y, w, .01, eta, groups, None, 2)[0]-central
            yield dict(split=split, eta=eta, predicted=np.linalg.norm(eta**2*cross),
                       actual=np.linalg.norm(diff), residual=np.linalg.norm(diff-eta**2*cross))


def diagnostics(x, y, out, rows):
    refs = out/"reference"
    refs.mkdir(exist_ok=True)
    rates = []
    for i, penalty in enumerate([.01, .1, 1.]):
        path = refs/f"opt{i}.npy"
        meta = refs/f"opt{i}.json"
        if not path.exists():
            w, info = solve(x, y, penalty)
            np.save(path, w)
            meta.write_text(json.dumps(info, indent=2))
        w, info = np.load(path), json.loads(meta.read_text())
        loss, g = loss_gradient(x, y, w, penalty)
        if abs(loss-info["loss"]) > 1e-10 or np.linalg.norm(g)>1.01e-6:
            raise ValueError("Incompatible reference")
        if i == 0:
            for row in rows:
                row["gap"] = row["objective"]-loss
            save_csv(out/"rounds.csv", rows)
            save_csv(out/"drift.csv", list(drift(x, y, w)))
        v = np.zeros_like(w)
        upper = info["L"]
        for t in range(11):
            value, grad = loss_gradient(x, y, v, penalty)
            rates.append(dict(penalty=penalty, step=t, observed=value-loss,
                              bound=(np.log(10)-info["dual"])*(1-penalty/upper)**t))
            v -= grad/upper
    save_csv(out/"rates.csv", rates)
    save_csv(out/"quadratic.csv", [sandbox(k) for k in (1,2,4,8,16,32)])
    save_csv(out/"variance.csv", list(sampling(x[:1000], y[:1000])))
    save_csv(out/"timing.csv", list(timing(x, y)))
    save_csv(out/"stress.csv", list(stress()))
    from .figures import summarize
    summarize(rows, out)


def stress():
    """Isolate the stability threshold and noise floor on unit curvature."""
    rng = np.random.default_rng(9)
    for eta, b in [(2.2, 0), (.1, 0), (.1, 1), (.1, 10), (.05, 10)]:
        w = np.ones(4000)
        for t in range(151):
            if t % 10 == 0:
                decay = (1-eta)**(2*t)
                floor = eta/(b*(2-eta)) if b else 0.
                yield dict(eta=eta, batch=b, step=t, prediction=decay+floor*(1-decay),
                           mean_square=np.mean(w*w))
            noise = rng.standard_normal(len(w))/np.sqrt(b) if b else 0.
            w -= eta*(w+noise)
