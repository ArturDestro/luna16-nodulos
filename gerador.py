import os

import numpy as np
import pandas as pd
import SimpleITK as sitk
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

def reamostrar(img, spacing_mm):
    size = [int(round(n * s / spacing_mm)) for n, s in zip(img.GetSize(), img.GetSpacing())]
    rs = sitk.ResampleImageFilter()
    rs.SetOutputSpacing([spacing_mm] * 3)
    rs.SetSize(size)
    rs.SetOutputOrigin(img.GetOrigin())
    rs.SetOutputDirection(img.GetDirection())
    rs.SetInterpolator(sitk.sitkLinear)
    rs.SetDefaultPixelValue(-1000)
    res = rs.Execute(img)
    arr = np.maximum(sitk.GetArrayFromImage(res).astype(np.float32), -1000)
    return res, arr


LIMIAR_AR = -320
VOL_MIN_L, VOL_MAX_L = 0.15, 7.5
MARGEM_MM = 7.0
FECHAMENTO_MM = 10.0
OSSO_HU = 280
ABERTURA_MM = 3.0
EST6 = ndi.generate_binary_structure(3, 1)

def _sem_ar_de_fora(ar):
    lab, n = ndi.label(ar)
    tam = np.bincount(lab.ravel()).astype(np.int64); tam[0] = 0
    cantos = np.unique(np.concatenate([lab[:, 0, 0], lab[:, 0, -1], lab[:, -1, 0], lab[:, -1, -1]]))
    tam[cantos] = 0
    return lab, tam

def _escolher_pulmoes(lab, tam, spacing_mm):
    voxel_l = spacing_mm ** 3 / 1e6
    cand = [int(l) for l in np.argsort(tam)[::-1][:10] if VOL_MIN_L <= tam[l] * voxel_l <= VOL_MAX_L]
    if not cand:
        return np.zeros(lab.shape, bool)
    centros = ndi.center_of_mass(lab > 0, lab, cand)
    _, H, W = lab.shape
    ok = [l for l, (z, y, x) in zip(cand, centros) if abs(y - H / 2) < 0.35 * H and abs(x - W / 2) < 0.35 * W]
    manter = np.zeros(len(tam), bool)
    manter[ok[:2]] = True
    return manter[lab]

def segmentar_ar_pulmonar(arr, spacing_mm, vol_min_total_l=0.5):
    """Etapas 1 a 3, com até 3 tentativas"""
    voxel_l = spacing_mm ** 3 / 1e6
    ar = arr < LIMIAR_AR
    lab, tam = _sem_ar_de_fora(ar)
    sem_fora = (tam > 0)[lab]
    pulm = _escolher_pulmoes(lab, tam, spacing_mm)
    if pulm.sum() * voxel_l >= vol_min_total_l:
        return ar, sem_fora, pulm, "-320 HU"

    ar2 = ndi.gaussian_filter(arr, 1.0) < -600
    lab, tam = _sem_ar_de_fora(ar2)
    pulm = _escolher_pulmoes(lab, tam, spacing_mm)
    if pulm.sum() * voxel_l >= vol_min_total_l:
        return ar, sem_fora, pulm, "-600 HU suavizado"

    erod = ndi.binary_erosion(ar2, EST6, iterations=2)
    lab, tam = _sem_ar_de_fora(erod)
    pulm = _escolher_pulmoes(lab, tam, spacing_mm)
    pulm = ndi.binary_dilation(pulm, EST6, iterations=2) & ar2
    nome = "-600 HU + erosão" if pulm.sum() * voxel_l >= vol_min_total_l else "FALHOU"
    return ar, sem_fora, pulm, nome

def separar_pulmoes(pulm, spacing_mm, razao_max=4.8, max_mm=40.0):
    """Etapa 4"""
    rot = np.zeros(pulm.shape, np.uint8)
    if not pulm.any():
        return rot, False, 0
    sl = ndi.find_objects(pulm.astype(np.uint8))[0]
    m = pulm[sl]

    def dois_maiores(mm):
        lab, n = ndi.label(mm)
        if n < 2:
            return None
        tam = np.bincount(lab.ravel()); tam[0] = 0
        a, b = np.argsort(tam)[::-1][:2]
        if tam[b] == 0 or tam[a] / tam[b] > razao_max:
            return None
        return lab == a, lab == b

    par, it, e = dois_maiores(m), 0, m
    while par is None and it < int(max_mm / spacing_mm):
        e = ndi.binary_erosion(e, EST6); it += 1
        if not e.any():
            break
        par = dois_maiores(e)
    if par is None:
        rot[pulm] = 1
        return rot, False, it
    a, b = par
    da = ndi.distance_transform_edt(~a)
    db = ndi.distance_transform_edt(~b)
    r = np.where(da <= db, 1, 2).astype(np.uint8) * m
    if ndi.center_of_mass(a)[2] > ndi.center_of_mass(b)[2]:
        r = np.where(r == 1, 2, np.where(r == 2, 1, 0)).astype(np.uint8)
    rot[sl] = r
    return rot, True, it

def _fechar_mm(m, spacing_mm, r_mm):
    p = int(np.ceil(r_mm / spacing_mm)) + 1
    mp = np.pad(m, p)
    dil = ndi.distance_transform_edt(~mp, sampling=spacing_mm) <= r_mm
    fech = ndi.distance_transform_edt(dil, sampling=spacing_mm) > r_mm
    return fech[p:-p, p:-p, p:-p] | m

def margem_por_pulmao(rot, arr, spacing_mm):
    """Etapas 5 e 6, cada pulmão sozinho"""
    env_total = np.zeros(rot.shape, bool)
    final = np.zeros(rot.shape, bool)
    for l in (1, 2):
        m = rot == l
        if not m.any():
            continue
        for z in np.where(m.any(axis=(1, 2)))[0]:
            m[z] = ndi.binary_fill_holes(m[z])
        r0 = int(np.ceil(FECHAMENTO_MM / spacing_mm)) + 1
        caixa0 = ndi.find_objects(m.astype(np.uint8))[0]
        sl0 = tuple(slice(max(s.start - r0, 0), s.stop + r0) for s in caixa0)
        m[sl0] = _fechar_mm(m[sl0], spacing_mm, FECHAMENTO_MM)
        env_total |= m
        r = int(np.ceil(MARGEM_MM / spacing_mm)) + 1
        caixa = ndi.find_objects(m.astype(np.uint8))[0]
        sl = tuple(slice(max(s.start - r, 0), s.stop + r) for s in caixa)
        mc = m[sl]
        nucleo = ndi.distance_transform_edt(mc, sampling=spacing_mm) > ABERTURA_MM
        aberto = ndi.distance_transform_edt(~nucleo, sampling=spacing_mm) <= ABERTURA_MM
        if not aberto.any():
            aberto = mc
        dist = ndi.distance_transform_edt(~aberto, sampling=spacing_mm)
        final[sl] |= (dist <= MARGEM_MM) | mc
    anel = final & ~env_total
    final &= ~(anel & ((arr > OSSO_HU) | (arr < LIMIAR_AR)))
    return env_total, final

def pulmao_passo_a_passo(arr, spacing_mm):
    """Devolve (etapas, info)"""
    etapas = {}
    ar, sem_fora, pulm, tentativa = segmentar_ar_pulmonar(arr, spacing_mm)
    etapas["1. ar (< -320 HU)"] = ar
    etapas["2. sem o ar de fora"] = sem_fora
    etapas[f"3. pulmões escolhidos ({tentativa})"] = pulm
    rot, separou, erosoes = separar_pulmoes(pulm, spacing_mm)
    etapas["4. direito (1) e esquerdo (2)"] = rot
    env, final = margem_por_pulmao(rot, arr, spacing_mm)
    etapas["5. fechamento por pulmão"] = env
    etapas[f"6. final: margem {MARGEM_MM:.0f} mm, sem osso"] = final

    ml = spacing_mm ** 3 / 1000
    v1, v2 = int((rot == 1).sum() * ml), int((rot == 2).sum() * ml)
    info = {"tentativa": tentativa, "separou": separou, "erosoes_para_separar": erosoes,
            "pulmoes_mL": int(pulm.sum() * ml), "direito_mL": v1, "esquerdo_mL": v2,
            "final_mL": int(final.sum() * ml), "crescimento_margem": round(final.sum() / max(pulm.sum(), 1), 2)}
    avisos = []
    if tentativa == "FALHOU":
        avisos.append("nenhum pulmão encontrado")
    elif info["pulmoes_mL"] < 1500:
        avisos.append("volume baixo (< 1500 mL)")
    if info["pulmoes_mL"] > 7500:
        avisos.append("volume alto (> 7500 mL): pode ter algo além do pulmão")
    if tentativa != "FALHOU" and not separou:
        avisos.append("não separou direito/esquerdo: um pulmão só ou máscara contaminada")
    if separou and max(v1, v2) > 3 * max(min(v1, v2), 1):
        avisos.append("pulmões muito desiguais (> 3x)")
    if info["crescimento_margem"] > 1.6:
        avisos.append("a margem cresceu a máscara mais de 60%")
    info["avisos"] = avisos
    return etapas, info


def nms(pos_mm, scores, raio_mm, max_n):
    ordem = np.argsort(scores)[::-1]
    pos = pos_mm[ordem]
    raio = np.broadcast_to(raio_mm, (len(scores),))[ordem]
    arvore = cKDTree(pos)
    suprimido = np.zeros(len(pos), bool)
    mantidos = []
    for i in range(len(pos)):
        if suprimido[i]:
            continue
        mantidos.append(i)
        if len(mantidos) >= max_n:
            break
        for j in arvore.query_ball_point(pos[i], r=raio[i]):
            if j > i:
                suprimido[j] = True
    return ordem[mantidos]

SIGMAS_MM = (1.5, 2.5, 3.5, 5.0, 7.0)

def detectar_classico(arr, mask, spacing_mm, limiar=100.0, max_n=300, sigmas_mm=SIGMAS_MM):
    """LoG normalizado em escala -> máximos locais -> NMS"""
    img = np.clip(arr, -1000, 200)
    respostas = []
    for s in sigmas_mm:
        sig = s / spacing_mm
        respostas.append((-(sig ** 2) * ndi.gaussian_laplace(img, sigma=sig)).astype(np.float32))
    pilha = np.stack(respostas)
    e_maximo = (pilha == ndi.maximum_filter(pilha, size=(3, 3, 3, 3))) & (pilha > limiar) & mask[None]
    coords = np.argwhere(e_maximo)
    vals = pilha[e_maximo]
    if len(vals) == 0:
        return np.zeros((0, 3), int), np.zeros(0), np.zeros(0)
    top = np.argsort(vals)[::-1][:max_n * 5]
    coords, vals = coords[top], vals[top]
    sigma = np.asarray(sigmas_mm)[coords[:, 0]]
    idx = coords[:, 1:]
    manter = nms(idx * spacing_mm, vals, np.maximum(3.0, np.sqrt(3) * sigma), max_n)
    return idx[manter], vals[manter], 2 * np.sqrt(3) * sigma[manter]


def idx_para_mundo(res_img, idx_zyx):
    if len(idx_zyx) == 0:
        return np.zeros((0, 3))
    origem = np.array(res_img.GetOrigin())
    D = np.array(res_img.GetDirection()).reshape(3, 3)
    sp = np.array(res_img.GetSpacing())
    return origem + (D @ (idx_zyx[:, ::-1] * sp).T).T


def gerar_candidatos(mhd_path, spacing_mm=1.5, limiar=100.0, max_n=300):
    uid = os.path.splitext(os.path.basename(mhd_path))[0]
    res, arr = reamostrar(sitk.ReadImage(mhd_path), spacing_mm)
    etapas, info = pulmao_passo_a_passo(arr, spacing_mm)
    mask = list(etapas.values())[-1]
    idx, score, diam = detectar_classico(arr, mask, spacing_mm, limiar=limiar, max_n=max_n)
    w = idx_para_mundo(res, idx)
    df = pd.DataFrame({"seriesuid": uid, "coordX": w[:, 0], "coordY": w[:, 1], "coordZ": w[:, 2],
                       "score": score, "diametro_est_mm": diam})
    return df.sort_values("score", ascending=False).reset_index(drop=True), info
