# Detecção de nódulos pulmonares em TC (LUNA16)

Detector de nódulos pulmonares em tomografias de tórax, em dois estágios: um **gerador clássico de candidatos**
(máscara do pulmão + filtro LoG, sem rede neural) e uma **CNN 2.5D** que decide, para cada candidato, se é nódulo.

**Resultados** (validação cruzada em 10 folds, avaliação oficial do LUNA16, 888 exames):
- com a lista oficial de candidatos (`candidates_V2.csv`): CPM **0,793** (IC 95% 0,766 a 0,819), 82% dos nódulos a 1 falso positivo por exame;
- pipeline completo, com o nosso gerador: CPM **0,688** (IC 95% 0,656 a 0,718), 70% dos nódulos a 1 falso positivo por exame.

## Como funciona

1. **Candidatos:** máscara do pulmão por limiar e morfologia, manchas pelo LoG em 5 escalas, até 2.000 por exame (`gerador.py`). Ou a lista oficial.
2. Cada candidato vira um cubo de 32×32×32 voxels (40 mm, 1,25 mm por voxel, em HU).
3. Três planos do cubo (axial, coronal e sagital, pelo centro) entram como os 3 canais de uma ResNet18 pré-treinada no ImageNet, sem a redução de resolução da entrada (primeira convolução com passo 1, sem maxpool).
4. Treino com amostragem balanceada (metade positivos por época), sem os achados excluídos pelo LUNA16, e early stopping pela AUPRC de validação.
5. Avaliação por nódulo (FROC e CPM) com as regras do script oficial do LUNA16.

## Como reproduzir

Os notebooks rodam a partir da raiz do repositório (eles importam os `.py` e leem `data/`).

**Pipeline final**

| # | Notebook | O que faz | Usa |
|---|---|---|---|
| 1 | `pipeline_dataPrep.ipynb` | exames → patches 32³ + `manifest.csv` | dados do LUNA16 |
| 2 | `triagem_resolucao.ipynb` | treina o modelo final nos 10 folds (`FOLDS = list(range(10))`) | `dataset.py`, `train.py`, `data/excluidos.csv` |
| 3 | `avaliacao_oficial.ipynb` | FROC, CPM com IC e comparação pareada | `froc_luna.py`, predições do passo 2 |
| 4 | `pipeline_completo.ipynb` | gerador próprio → modelo final → CPM nos 888 exames | `gerador.py`, pesos do passo 2 |
| 5 | `visualizacao.ipynb` | galerias com Grad-CAM | pesos do passo 2 |

Para pular o passo 2, baixe os pesos da Release (seção abaixo).

**Experimentos** (pasta `experimentos/`: como chegamos ao modelo final)

| Arquivo | O que testou |
|---|---|
| `experimentos/validacao_cruzada.ipynb` | 3 cortes axiais × planos ortogonais, 10 folds |
| `experimentos/triagem_fase3.ipynb` | augmentation 3D (descartado) |
| `experimentos/triagem_lr.ipynb` | LR com decaimento (descartado) |
| `experimentos/triagem_limpo.ipynb` | treino sem os achados excluídos (sem ganho) |
| `experimentos/candidatos_switch.ipynb` | desenvolvimento do gerador de candidatos, passo a passo |
| `experimentos/calcular_normalizacao.ipynb` | média e desvio usados no `dataset.py` |
| `model.py` | ResNet18 original (usada pelos notebooks de experimento) |
| `teste_froc.py` | testes da avaliação oficial |

Os notebooks de `experimentos/` voltam para a raiz na primeira célula, então os caminhos são os mesmos do pipeline final.

As pastas `cv/`, `cv_ortogonais/`, `triagem*/`, `avaliacao_oficial/`, `pipeline_completo/` e `visualizacao/` guardam
os resultados (históricos de treino, tabelas e figuras) de cada notebook.

## Dados

LUNA16 no Zenodo (registros 3723295 e 4121926), em `data/`: `subset0/` a `subset9/`, `candidates_V2.csv`,
`annotations.csv` e `annotations_excluded.csv` (este vem no `evaluationScript.zip`).

## Pesos da rede (checkpoints)

Modelo final: ResNet18 2.5D sem a redução inicial, um checkpoint por fold (`fold0.pth` … `fold9.pth`, ~43 MB cada).
Não estão no repositório; baixe o `modelo_final.zip` da Release e descompacte em `triagem_res/sem_reducao/`:

**https://github.com/ArturDestro/luna16-nodulos/releases/tag/1.0**

O exame do subset *k* deve ser classificado pelo `fold{k}.pth`, que não o viu no treino.

## Resultados

| Configuração | Candidatos | CPM (IC 95%) | Sensib. a 1 FP/exame |
|---|---|---|---|
| 3 cortes axiais | lista oficial | 0,663 (0,635 a 0,691) | 0,683 |
| Planos ortogonais | lista oficial | 0,732 (0,703 a 0,760) | 0,752 |
| Ortogonais, sem a redução inicial | lista oficial | **0,793 (0,766 a 0,819)** | **0,819** |
| Ortogonais, sem a redução inicial | **gerador próprio** | **0,688 (0,656 a 0,718)** | 0,704 |

- **O que ajudou:** planos ortogonais (+0,069 de CPM) e tirar a redução de resolução da entrada (+0,060), os dois com ganho em 10 de 10 folds.
- **Sem ganho** (testados em 3 folds): augmentation 3D, LR com decaimento, tirar do treino os achados excluídos.
- **Nódulos pequenos:** com 1 FP/exame, os de 4–6 mm (38% do total) subiram de 70% para 79%.
- **Gerador próprio:** toca 89,2% dos nódulos (a lista oficial, 98,3%). Com 300 candidatos por exame tocava só ~52% (no subset 0); o LoG achava os nódulos, mas o limite os cortava.

## Uso de IA generativa

Parte do código foi escrita com o Claude (Anthropic). Ferramenta, prompts e explicação do código em [`USO_DE_IA.md`](USO_DE_IA.md).

## Requisitos

Python 3 com `torch`, `torchvision`, `numpy`, `pandas`, `scikit-learn`, `scipy`, `SimpleITK`, `matplotlib`, `tqdm`.
O treino precisa de GPU; o resto roda em CPU.
