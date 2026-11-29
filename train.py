import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = None


def fixar_semente(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def metricas(labels, probs, limiar=0.5):
    """Métricas de um conjunto"""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs >= limiar).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(labels, preds, labels=[0, 1]).ravel()
    duas_classes = len(np.unique(labels)) == 2
    return {
        "auprc": average_precision_score(labels, probs) if duas_classes else float("nan"),
        "auroc": roc_auc_score(labels, probs) if duas_classes else float("nan"),
        "precision": p, "recall": r, "f1": f1,
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def run_epoch(model, loader, criterion, optimizer=None, device="cpu", limiar=0.5, progresso=True, desc=""):
    """Uma passada pelo loader"""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    barra = tqdm(loader, desc=desc, leave=False) if (progresso and tqdm is not None) else None
    loss = 0.0
    all_probs, all_labels = [], []
    with torch.set_grad_enabled(is_train):
        for i, (inputs, labels) in enumerate(barra if barra is not None else loader):
            inputs = inputs.to(device)
            labels = labels.to(device)

            logits = model(inputs)
            batch_loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                batch_loss.backward()
                optimizer.step()

            loss += batch_loss.item()
            all_probs.append(torch.softmax(logits, dim=1)[:, 1].detach().cpu())
            all_labels.append(labels.detach().cpu())
            if barra is not None and i % 10 == 0:
                barra.set_postfix(loss=f"{loss / (i + 1):.4f}")

    probs = torch.cat(all_probs).numpy()
    labels = torch.cat(all_labels).numpy()
    return {"loss": loss / len(loader), **metricas(labels, probs, limiar)}


@torch.no_grad()
def predizer(model, loader, device="cpu"):
    """Probabilidade de nódulo para cada amostra do loader, na ordem do loader"""
    model.eval()
    probs, labels = [], []
    for inputs, y in loader:
        probs.append(torch.softmax(model(inputs.to(device)), dim=1)[:, 1].cpu())
        labels.append(y)
    return torch.cat(labels).numpy(), torch.cat(probs).numpy()


def treinar(model, train_loader, val_loader, criterion, optimizer, device="cpu",
            max_epocas=100, paciencia=15, caminho_pesos="melhor_modelo.pth",
            caminho_historico="historico.csv", limiar=0.5, scheduler=None):
    historico = []
    melhor_auprc, melhor_epoca, sem_melhora = -1.0, -1, 0

    for epoca in range(max_epocas):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch(model, train_loader, criterion, optimizer, device, limiar, desc=f"época {epoca} treino")
        va = run_epoch(model, val_loader, criterion, None, device, limiar, desc=f"época {epoca} validação")

        melhorou = va["auprc"] > melhor_auprc
        if melhorou:
            melhor_auprc, melhor_epoca, sem_melhora = va["auprc"], epoca, 0
            torch.save(model.state_dict(), caminho_pesos)
        else:
            sem_melhora += 1

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(va["auprc"])
            else:
                scheduler.step()

        linha = {"epoca": epoca, "tempo_s": round(time.time() - t0, 1), "lr": lr,
                 **{f"train_{k}": v for k, v in tr.items()},
                 **{f"val_{k}": v for k, v in va.items()}}
        historico.append(linha)
        pd.DataFrame(historico).to_csv(caminho_historico, index=False)

        print(f"[{epoca:3d}] loss treino {tr['loss']:.4f} | val: loss {va['loss']:.4f} "
              f"AUPRC {va['auprc']:.3f} recall {va['recall']:.2f} prec {va['precision']:.2f} F1 {va['f1']:.2f} "
              f"FP {va['fp']} | lr {lr:.1e} | {linha['tempo_s']} s" + ("  <- melhor" if melhorou else ""))

        if sem_melhora >= paciencia:
            print(f"Parou: {paciencia} épocas sem melhorar a AUPRC de validação.")
            break

    print(f"Melhor época: {melhor_epoca} (AUPRC val {melhor_auprc:.3f}), pesos em {caminho_pesos}")
    return pd.DataFrame(historico), melhor_epoca


def bootstrap_por_exame(labels, probs, exames, metrica=average_precision_score, n=1000, seed=0):
    labels, probs, exames = np.asarray(labels), np.asarray(probs), np.asarray(exames)
    unicos = np.unique(exames)
    idx_por_exame = {e: np.where(exames == e)[0] for e in unicos}
    rng = np.random.default_rng(seed)
    valores = []
    for _ in range(n):
        sorteio = rng.choice(unicos, size=len(unicos), replace=True)
        idx = np.concatenate([idx_por_exame[e] for e in sorteio])
        if labels[idx].min() == labels[idx].max():
            continue
        valores.append(metrica(labels[idx], probs[idx]))
    lo, hi = np.percentile(valores, [2.5, 97.5])
    return metrica(labels, probs), lo, hi
