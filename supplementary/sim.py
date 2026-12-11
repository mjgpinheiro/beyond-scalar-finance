import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss

rng = np.random.default_rng(20261127)
N, KAPPA, THR = 20, 0.55, 0.25

def gen(kind):
    if kind == 0:   # diversified
        p = rng.uniform(0.25, 0.45)
        A = (rng.random((N, N)) < p) * rng.lognormal(0, 0.5, (N, N))
    else:           # concentrated: h hubs
        h = 2
        p = rng.uniform(0.05, 0.15)
        A = (rng.random((N, N)) < p) * rng.lognormal(0, 0.5, (N, N))
        ph = rng.uniform(0.6, 0.95)
        gain = rng.uniform(3, 8)
        for k in range(h):
            A[:, k] = (rng.random(N) < ph) * rng.lognormal(0, 0.5, N) * gain
            A[k, :] = (rng.random(N) < ph) * rng.lognormal(0, 0.5, N) * gain
    np.fill_diagonal(A, 0)
    return A / A.sum()          # total exposure E = 1 for every network

def cascade_worst(W):
    s = W.sum(1)                       # interbank assets of i
    cap = KAPPA * s                    # loss absorbing capacity
    worst = 0.0
    for k in range(N):
        f = np.zeros(N, bool); f[k] = True
        while True:
            loss = W[:, f].sum(1)
            nf = f | (loss > cap + 1e-15)
            if nf.sum() == f.sum(): break
            f = nf
        worst = max(worst, f.mean())
    return worst

M = 8000
kinds = rng.integers(0, 2, M)
Ws = np.array([gen(k) for k in kinds])
Zc = np.array([cascade_worst(W) for W in Ws])
Z = (Zc >= THR).astype(int)
print("P(Z=1)=%.3f  | class0: %.3f class1: %.3f" % (Z.mean(), Z[kinds==0].mean(), Z[kinds==1].mean()))
print("total exposure min/max:", Ws.sum((1,2)).min(), Ws.sum((1,2)).max())

def H(z):
    p = z.mean(); return -(p*np.log2(p)+(1-p)*np.log2(1-p))

reps = {}
reps["k0 total exposure"] = Ws.sum((1,2))[:, None]
out_s, in_s = Ws.sum(2), Ws.sum(1)
tot = (out_s + in_s)
reps["k1 concentration (HHI of node strengths)"] = ((tot/tot.sum(1,keepdims=True))**2).sum(1)[:, None]
reps["k2 strength vectors (in,out)"] = np.hstack([out_s, in_s])
reps["k3 full exposure matrix"] = Ws.reshape(M, -1)
tr = np.arange(M) < M//2; te = ~tr
Hz = H(Z[te])
print("H(Z) test = %.3f bits" % Hz)
res = {}
for name, X in reps.items():
    if X.shape[1] <= 1:
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=100, max_iter=2000))
        if name.startswith("k1"):  # allow nonlinearity via log
            X = np.log(X)
    else:
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0)
    clf.fit(X[tr], Z[tr])
    pr = np.clip(clf.predict_proba(X[te])[:,1], 1e-6, 1-1e-6)
    ce = log_loss(Z[te], pr, labels=[0,1]) / np.log(2)
    mi = max(Hz - ce, 0)
    acc = ((pr>0.5)==Z[te]).mean()
    res[name] = (X.shape[1], mi, acc)
    print("%-45s dim=%4d  I_lb=%.3f bits  acc=%.3f" % (name, X.shape[1], mi, acc))
