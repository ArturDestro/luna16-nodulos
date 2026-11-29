import numpy as np
import pandas as pd

TAXAS_FP = (0.125, 0.25, 0.5, 1, 2, 4, 8)
COLS = ["coordX", "coordY", "coordZ"]


def casar_candidatos(sub, ann, excl, seriesuids):
    """Classifica cada candidato de `sub` (seriesuid, coordX/Y/Z, probability)"""
    seriesuids = list(dict.fromkeys(seriesuids))
    sub_g = {u: g for u, g in sub.groupby("seriesuid")}
    ann_g = {u: g for u, g in ann.groupby("seriesuid")}
    exc_g = {u: g for u, g in excl.groupby("seriesuid")} if excl is not None else {}
    nod_linhas, fp_linhas = [], []
    for u in seriesuids:
        c = sub_g.get(u)
        a = ann_g.get(u)
        P = c["probability"].values if c is not None else np.zeros(0)
        C = c[COLS].values if c is not None else np.zeros((0, 3))
        livre = np.ones(len(P), bool)
        if a is not None:
            A = a[COLS].values
            r2 = (a["diameter_mm"].values / 2.0) ** 2
            D = ((C[:, None, :] - A[None, :, :]) ** 2).sum(-1) if len(P) else np.zeros((0, len(A)))
            acerta = D < r2[None, :]
            for j in range(len(A)):
                m = acerta[:, j]
                nod_linhas.append((u, a["diameter_mm"].values[j], P[m].max() if m.any() else -np.inf))
            livre &= ~acerta.any(axis=1)
        e = exc_g.get(u)
        if e is not None and len(P):
            E = e[COLS].values
            dE = e["diameter_mm"].values.astype(float)
            dE = np.where(dE < 0, 10.0, dE)
            DE = ((C[:, None, :] - E[None, :, :]) ** 2).sum(-1)
            livre &= ~(DE < ((dE / 2.0) ** 2)[None, :]).any(axis=1)
        for p in P[livre]:
            fp_linhas.append((u, p))
    nodulos = pd.DataFrame(nod_linhas, columns=["seriesuid", "diameter_mm", "prob_max"])
    fps = pd.DataFrame(fp_linhas, columns=["seriesuid", "probability"])
    return nodulos, fps


def _curva(tp_scores, tp_w, fp_scores, fp_w, n_nodulos, n_exames):
    s = np.concatenate([tp_scores, fp_scores])
    w_tp = np.concatenate([tp_w, np.zeros_like(fp_w)])
    w_fp = np.concatenate([np.zeros_like(tp_w), fp_w])
    ordem = np.argsort(-s, kind="mergesort")
    s, w_tp, w_fp = s[ordem], w_tp[ordem], w_fp[ordem]
    ctp, cfp = np.cumsum(w_tp), np.cumsum(w_fp)
    ultimo = np.r_[s[1:] != s[:-1], True]
    fps = cfp[ultimo] / n_exames
    sens = ctp[ultimo] / n_nodulos
    return np.r_[0.0, fps], np.r_[0.0, sens]


def sens_nas_taxas(fps, sens, taxas=TAXAS_FP):
    return np.interp(taxas, fps, sens)


def froc(nodulos, fps_df, n_exames, taxas=TAXAS_FP):
    """Devolve (fps, sens, sensibilidade nas taxas, CPM)"""
    tp = nodulos["prob_max"].values
    achado = np.isfinite(tp)
    f, s = _curva(tp[achado], np.ones(achado.sum()), fps_df["probability"].values,
                  np.ones(len(fps_df)), len(nodulos), n_exames)
    st = sens_nas_taxas(f, s, taxas)
    return f, s, st, float(np.mean(st))


def _preparar_bootstrap(nodulos, fps_df, seriesuids):
    idx = {u: i for i, u in enumerate(seriesuids)}
    tp = nodulos["prob_max"].values
    achado = np.isfinite(tp)
    s = np.concatenate([tp[achado], fps_df["probability"].values])
    ex = np.concatenate([nodulos["seriesuid"].map(idx).values[achado], fps_df["seriesuid"].map(idx).values])
    e_tp = np.r_[np.ones(achado.sum(), bool), np.zeros(len(fps_df), bool)]
    ordem = np.argsort(-s, kind="mergesort")
    s, ex, e_tp = s[ordem], ex[ordem], e_tp[ordem]
    return dict(n=len(seriesuids), ex=ex, e_tp=e_tp, ultimo=np.r_[s[1:] != s[:-1], True],
                nod_ex=nodulos["seriesuid"].map(idx).values)


def _cpm_amostra(prep, peso_ex, taxas):
    w = peso_ex[prep["ex"]]
    ctp = np.cumsum(np.where(prep["e_tp"], w, 0.0))[prep["ultimo"]]
    cfp = np.cumsum(np.where(prep["e_tp"], 0.0, w))[prep["ultimo"]]
    f = np.r_[0.0, cfp / peso_ex.sum()]
    s = np.r_[0.0, ctp / peso_ex[prep["nod_ex"]].sum()]
    st = sens_nas_taxas(f, s, taxas)
    return st, float(np.mean(st))


def bootstrap_froc(nodulos, fps_df, seriesuids, n=1000, seed=0, taxas=TAXAS_FP):
    """IC 95% do CPM e da sensibilidade em cada taxa, sorteando EXAMES com reposição"""
    seriesuids = list(dict.fromkeys(seriesuids))
    prep = _preparar_bootstrap(nodulos, fps_df, seriesuids)
    rng = np.random.default_rng(seed)
    sts, cpms = [], []
    for _ in range(n):
        peso = np.bincount(rng.integers(0, prep["n"], prep["n"]), minlength=prep["n"]).astype(float)
        st, c = _cpm_amostra(prep, peso, taxas)
        sts.append(st); cpms.append(c)
    sts, cpms = np.array(sts), np.array(cpms)
    return np.percentile(cpms, [2.5, 97.5]), np.percentile(sts, [2.5, 97.5], axis=0)


def bootstrap_pareado_cpm(a, b, seriesuids, n=1000, seed=0, taxas=TAXAS_FP):
    """a, b: (nodulos, fps) de dois modelos nos MESMOS exames"""
    seriesuids = list(dict.fromkeys(seriesuids))
    pa, pb = _preparar_bootstrap(*a, seriesuids), _preparar_bootstrap(*b, seriesuids)
    rng = np.random.default_rng(seed)
    difs = []
    for _ in range(n):
        peso = np.bincount(rng.integers(0, pa["n"], pa["n"]), minlength=pa["n"]).astype(float)
        difs.append(_cpm_amostra(pb, peso, taxas)[1] - _cpm_amostra(pa, peso, taxas)[1])
    difs = np.array(difs)
    return np.percentile(difs, [2.5, 97.5]), float((difs <= 0).mean())
