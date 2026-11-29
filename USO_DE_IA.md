# Uso de IA generativa

**Ferramenta:** Claude (Anthropic), pelo claude.ai, de setembro a novembro de 2026. Nenhuma outra IA foi usada.

**Divisão:** o Claude escreveu parte do código e dos notebooks e sugeriu experimentos. O grupo baixou e
organizou os dados, rodou todo o treino e a avaliação na própria GPU, leu os resultados e tomou as decisões:
gerador de candidatos por visão clássica sem as máscaras oficiais, abordagem mais simples, ortogonais nos 10 folds,
sem ensemble, testar LR com decaimento e resolução.

## Prompts (exemplos literais, por etapa)

- **Planejamento:** "roadmap" · "qual o roadmap de testes ?"
- **Gerador:** "minha ideia era gerar os proprios candidates para nao depender do csv"  · "queria nao usar mascaras oficiais"
- **Entendimento:** "qual o fluxo dos dados na rede"
- **Experimentos:** "o ideal nao seria uma validacao cruzada usando soh os 3 planos ?" · "acho q quero testar com lr descaido"
- **Depuração:** "ele ta aumentando o numero de processos com o tempo"
- **Avaliação e pipeline:** "numero 0" (FROC/CPM oficial) · "e aumentar para 3000 o max candidates ?"

## Como o código funciona

- **`dataset.py`:** cada candidato é um cubo 32³ em HU. Corta em [−1000, 400] HU, normaliza e monta 3 canais (axial,
  coronal e sagital pelo centro), que é a entrada 2.5D. Como só 1 em 484 candidatos é nódulo, o
  `WeightedRandomSampler` monta épocas com ~50% de positivos.
- **Modelo:** ResNet18 do ImageNet com saída de 2 classes. Na versão final, `conv1` tem passo 1 e não tem `maxpool`.
  A ResNet reduzia a imagem 4× logo na entrada, e um nódulo de 4 mm (~3 voxels) sumia.
- **`train.py`:** treina e valida a cada época e guarda os pesos com a melhor AUPRC (acurácia não serve com 99,8% de
  negativos). Para após 15 épocas sem melhora.
- **`froc_luna.py`:** regras do LUNA16. Acerto se o candidato está a menos de um raio do nódulo; um acerto por
  nódulo; candidatos sobre achados excluídos são ignorados. O CPM é a média da sensibilidade de 1/8 a 8 FP/exame.
  O intervalo de confiança vem de um bootstrap que sorteia exames.
- **`gerador.py`:**
  1. reamostra para 1,5 mm;
  2. faz a máscara do pulmão por limiar (−320 HU), remove o ar de fora, separa os dois pulmões e fecha cada um
     morfologicamente (para pegar nódulos colados na parede);
  3. aplica o LoG (Laplaciano da Gaussiana) em 5 escalas e pega os máximos locais;
  4. aplica supressão de não-máximos e fica com até 2.000 candidatos por exame.
- **Grad-CAM (`visualizacao`):** o gradiente da nota "nódulo" em relação à saída da `layer3` pondera os mapas dessa
  camada e mostra onde a rede olhou.

**Conferência:** `teste_froc.py` compara a avaliação com casos montados à mão. Toda melhoria só foi aceita com
intervalo de confiança pareado acima de zero.