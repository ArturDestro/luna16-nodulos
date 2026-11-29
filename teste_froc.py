import numpy as np, pandas as pd
import froc_luna as F

ann = pd.DataFrame([("A", 0, 0, 0, 10.0), ("A", 50, 0, 0, 6.0), ("B", 0, 0, 0, 8.0)],
                   columns=["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"])
excl = pd.DataFrame([("A", 100, 0, 0, -1.0)], columns=["seriesuid", "coordX", "coordY", "coordZ", "diameter_mm"])
sub = pd.DataFrame([
    ("A", 1, 0, 0, 0.9),
    ("A", 3, 0, 0, 0.95),
    ("A", 5, 0, 0, 0.99),
    ("A", 103, 0, 0, 0.97),
    ("A", 200, 0, 0, 0.5),
    ("B", 30, 0, 0, 0.8),
    ("C", 0, 0, 0, 0.7),
], columns=["seriesuid", "coordX", "coordY", "coordZ", "probability"])
nod, fps = F.casar_candidatos(sub, ann, excl, ["A", "B", "C"])
print(nod.to_string(index=False)); print("FPs:", sorted(fps["probability"].tolist(), reverse=True))
assert nod["prob_max"].tolist()[0] == 0.95 and np.isinf(nod["prob_max"].tolist()[1]) and np.isinf(nod["prob_max"].tolist()[2])
assert sorted(fps["probability"].tolist()) == [0.5, 0.7, 0.8, 0.99]
f, s, st, cpm = F.froc(nod, fps, n_exames=3)
print("curva fps:", np.round(f, 3).tolist(), "| sens:", np.round(s, 3).tolist())
assert np.allclose(f, [0, 1/3, 1/3, 2/3, 1, 4/3]) and np.allclose(s, [0, 0, 1/3, 1/3, 1/3, 1/3])
ann2 = pd.DataFrame([("D", 0, 0, 0, 10.0), ("D", 4, 0, 0, 10.0)], columns=ann.columns)
sub2 = pd.DataFrame([("D", 2, 0, 0, 0.6)], columns=sub.columns)
n2, f2 = F.casar_candidatos(sub2, ann2, None, ["D"])
assert n2["prob_max"].tolist() == [0.6, 0.6] and len(f2) == 0
print("casos à mão: OK")

def ingenuo(sub, ann, excl, uids, taxas=F.TAXAS_FP):
    nod_scores, fp_scores, total = [], [], 0
    for u in uids:
        cs = sub[sub.seriesuid == u].to_dict("records")
        restantes = list(range(len(cs)))
        for a in ann[ann.seriesuid == u].to_dict("records"):
            total += 1
            r2 = (a["diameter_mm"] / 2) ** 2
            matches = [i for i in range(len(cs)) if sum((cs[i][k] - a[k]) ** 2 for k in F.COLS) < r2]
            nod_scores.append(max(cs[i]["probability"] for i in matches) if matches else None)
            restantes = [i for i in restantes if i not in matches]
        for e in excl[excl.seriesuid == u].to_dict("records"):
            d = e["diameter_mm"] if e["diameter_mm"] >= 0 else 10.0
            restantes = [i for i in restantes if sum((cs[i][k] - e[k]) ** 2 for k in F.COLS) >= (d / 2) ** 2]
        fp_scores += [cs[i]["probability"] for i in restantes]
    ts = sorted(set([x for x in nod_scores if x is not None] + fp_scores), reverse=True)
    fpsx = [0.0] + [sum(p >= t for p in fp_scores) / len(uids) for t in ts]
    sensx = [0.0] + [sum(x is not None and x >= t for x in nod_scores) / total for t in ts]
    st = np.interp(taxas, fpsx, sensx)
    return st, float(np.mean(st))

rng = np.random.default_rng(3)
for rodada in range(5):
    uids = [f"S{i}" for i in range(40)]
    A, E, Sb = [], [], []
    for u in uids:
        for _ in range(rng.integers(0, 3)):
            c = rng.uniform(-60, 60, 3); A.append((u, *c, float(rng.uniform(3, 25))))
            for _ in range(rng.integers(0, 3)):
                Sb.append((u, *(c + rng.normal(0, 4, 3)), float(rng.beta(4, 2))))
        for _ in range(rng.integers(0, 2)):
            c = rng.uniform(-60, 60, 3); E.append((u, *c, float(rng.choice([-1.0, 4.0, 6.0]))))
            Sb.append((u, *(c + rng.normal(0, 3, 3)), float(rng.beta(2, 2))))
        for _ in range(rng.integers(5, 30)):
            Sb.append((u, *rng.uniform(-80, 80, 3), float(rng.beta(1, 5))))
    ann_r = pd.DataFrame(A, columns=["seriesuid", *F.COLS, "diameter_mm"])
    exc_r = pd.DataFrame(E, columns=["seriesuid", *F.COLS, "diameter_mm"])
    sub_r = pd.DataFrame(Sb, columns=["seriesuid", *F.COLS, "probability"])
    nod, fps = F.casar_candidatos(sub_r, ann_r, exc_r, uids)
    _, _, st, cpm = F.froc(nod, fps, len(uids))
    st_i, cpm_i = ingenuo(sub_r, ann_r, exc_r, uids)
    assert np.allclose(st, st_i), (st, st_i)
    prep = F._preparar_bootstrap(nod, fps, uids)
    assert np.isclose(F._cpm_amostra(prep, np.ones(len(uids)), F.TAXAS_FP)[1], cpm)
    print(f"rodada {rodada}: {len(nod)} nódulos, {len(fps)} FP | CPM {cpm:.4f} = ingênuo {cpm_i:.4f}")

(ci, ci_t) = F.bootstrap_froc(nod, fps, uids, n=300)
print("IC 95% do CPM:", np.round(ci, 3))
(ci_d, frac) = F.bootstrap_pareado_cpm((nod, fps), (nod, fps), uids, n=50)
print("pareado de um modelo com ele mesmo:", ci_d, frac)
assert np.allclose(ci_d, 0)
print("tudo OK")
