# Trainer NumPy V4 — laboratório MDL

Experimentos inspirados no artigo [Bridging Kolmogorov Complexity and Deep
Learning: Asymptotically Optimal Description Length Objectives for
Transformers](https://arxiv.org/abs/2509.22445) (ICLR 2026).
Não é uma reprodução da prova assintótica, do compilador ALTA nem da arquitetura
encoder usada no artigo. Nosso backend continua sendo um Transformer causal
com NumPy/autograd próprio, sem PyTorch. O dataset e o tokenizer V4/V5 continuam
iguais. Nenhum modelo pré-treinado é necessário.

## 1. Primeiro experimento do zero

Use uma pasta de saída nova. `--arch-from` lê a configuração de um checkpoint
compatível, mas **não importa seus pesos**; evita depender de variáveis shell.

```bash
git pull origin main
python3 -m educational_numpy.train_v4 \
    --data tokens/pretrain-v1 \
    --arch-from checkpoints/pretrain-v3-zero/best.npz \
    --output checkpoints/pretrain-v4-rate \
    --steps 10000 --schedule-steps 10000 \
    --lr-schedule cosine --lr 0.003 --min-lr 0.00015 --warmup-steps 300 \
    --batch-size 4 --grad-accum-steps 2 --dropout 0.1 --subword-dropout 0 \
    --mdl-mode rate --mdl-weight 0.02 --mdl-warmup-steps 500 \
    --mdl-scale 0.05 --quant-step 0.01 \
    --eval-every 200 --eval-batches 64 --patience 10 \
    --save-every 200 --keep-every 1000 --generate-every 500
```

Isto é uma **hipótese experimental**, não um hiperparâmetro comprovadamente
ótimo. Escolhemos a mesma programação de LR e o mesmo volume máximo de dados
do V3 (10 mil updates). Early stopping pode reduzir esse volume. Se quiser
garantir o mesmo orçamento, use `--patience 0` também nos controles. Use
`--seed 42` (default) em todos ou compare várias seeds. As dimensões também
podem ser dadas diretamente com --dim/--layers/--heads/--hidden-dim/--context.

## 2. Objetivos e normalização

Todos os modos mantêm o cálculo de Cross-Entropy, AdamW, dropout, clipping,
scheduler, acumulação, geração e métricas do V3. O novo termo é aplicado uma
vez por atualização (depois de todos os microbatches, antes do clipping):

    objective_loss = data_loss + effective_lambda * (rate_nats + grid_weight * grid_cost) / N

N é o número de alvos canônicos elegíveis no corpus de treino, não o
tamanho do microbatch. Isso aproxima uma regularização de descrição por alvo;
como usamos janelas aleatórias sobrepostas, não é uma codificação literal
de todo o corpus. O modo weighted/assistant continua funcionando, mas N
é a contagem canônica total, não a massa ponderada. Compare com o mesmo modo
de loss. O coeficiente cresce linearmente até --mdl-weight nos primeiros
--mdl-warmup-steps updates (0 aplica o coeficiente imediatamente).

| --mdl-mode | Objetivo |
|---|---|
| none | Controle: Cross-Entropy, igual à trajetória V3 na mesma configuração |
| rate | Relaxação diferenciável do custo de um bin sob prior logístico fixo |
| quant | Rate + atração suave para os níveis de uma grade uniforme |
| variational | CE esperada em pesos amostrados + estimativa Monte Carlo de KL |

### rate

A massa de um bin centrado no peso w é
sigmoid((w+delta/2)/s) - sigmoid((w-delta/2)/s), com escala s fixa.
Usamos seu -log em nats e derivada analítica numericamente estável.
O modelo mantém pesos contínuos. O custo é uma relaxação suave do
código sobre a grade, **não** tamanho de arquivo.

### quant

Acrescenta 1-cos(2*pi*w/delta), atraindo suavemente para múltiplos de delta.
`--quant-strength 0.1` controla essa atração, `--quant-step 0.01`
define delta em unidades dos pesos. Não arredondamos pesos durante a
retropropagação; portanto não é QAT com straight-through. Avalie o efeito
da quantização real após o treino. Para comparar, execute a mesma configuração
com `--mdl-mode quant` e outra pasta de saída (por exemplo pretrain-v4-quant).

### variational

O posterior de cada matriz é uma família de Gaussianas independentes:
cada peso tem sua média aprendida e a matriz compartilha um desvio padrão
aprendido. O prior é uma GMM adaptativa compartilhada pelas matrizes.
`--gmm-components 5` (2–16), `--mdl-scale 0.05` e
`--posterior-std 0.001` inicializam prior e posterior.
Sorteamos um único conjunto de matrizes por update, reutilizando-o nos
microbatches, e propagamos os gradientes de CE e KL pela reparametrização.
Usamos log-scales limitados para estabilidade. Os vetores de normalização
são determinísticos e não recebem penalidade MDL.

A KL MC pode ser negativa devido a ruído amostral; ela estima uma grandeza
cuja esperança é não negativa. A variante é mais restrita que o artigo
(posterior Gaussiano, escala por matriz, prior GMM compartilhado), não
inclui o custo explícito de codificar o prior e não implementa bits-back
real. O valor em bits da KL não é tamanho de arquivo. Em avaliações/chat
usamos as médias dos pesos aprendidos, não uma marginalização Monte Carlo
completa. A mistura pode colapsar; acompanhamos pesos, centros, escalas,
entropia efetiva das componentes e desvio padrão posterior médio. O número
efetivo de componentes não prova multimodalidade.

Para o experimento variacional, use outra pasta e `--mdl-mode variational`.
Comece com 0.02 ou reduza para 0.005 se prejudicar a CE. O modo variational
usa ruído de pesos mesmo se --mdl-weight for zero (não é o controle V3).

## 3. Métricas separadas

Eventos train:
- loss: NLL média dos dados (nos pesos amostrados, no modo variational).
- objective_loss: a loss de atualização incluindo a penalidade.
- mdl_rate_nats / mdl_rate_bits_estimate: relaxação de rate ou estimativa KL.
- mdl_grid_cost e mdl_penalty: termos de regularização.
- mdl_weight_effective: coeficiente já com warmup.
- Em variational, os campos gmm_* e posterior_std_mean são pré-update.

Eventos validation:
- mesmas métricas da V3 (CE da média, accuracy, perplexidade, bits/byte).
- weight_raw_bytes: tamanho dos tensores float (sem metadados).
- weight_lossless_npz_bytes: tamanho de um NPZ real comprimido sem perdas,
  contendo somente pesos e cabeçalho/config.
- weight_quantized_npz_bytes: arquivo real com matrizes arredondadas para
  a grade. Índices usam int8, int16 ou int32 conforme a faixa, e vetores
  de normalização continuam float. Não é bit-packing de 4 bits.
- weight_*_bits_per_parameter: incorpora overhead do NPZ.
- quantized_matrix_rmse, quantized_matrix_zero_fraction: distorção e
  proporção de índices zero nas matrizes.
- opcional --eval-quantized: mede a loss da rede depois de dequantizar os
  pesos comprimidos, usando exatamente as mesmas janelas de validação.

Os tamanhos excluem o tokenizer compartilhado, estados do AdamW e parâmetros
auxiliares de treino. Isso permite comparar artefatos de inferência.
`best.npz` e early stopping continuam escolhidos pela **loss de validação
não penalizada**, para não confundir compressão com qualidade linguística.
Somente as validações programadas pelo `--eval-every` afetam essa decisão.
Se o último passo ficar fora da cadência, a avaliação de fim de sessão é
informativa (`report_only: true`); use `last.npz` para obter os pesos finais.

## 4. Comparar e exportar um modelo real

Avalie os mesmos checkpoints com as mesmas janelas e o mesmo passo de
quantização. Por exemplo:

```bash
for model in pretrain-v3-zero pretrain-v4-rate
do
    python3 -m educational_numpy.complexity \
        --model "checkpoints/$model" --eval-data tokens/pretrain-v1 \
        --eval-batches 64 --batch-size 4 --seed 42 --quant-step 0.01
done
```

Exportar um arquivo para uso no chat (não substitui o checkpoint treinável):

```bash
python3 -m educational_numpy.complexity \
    --model checkpoints/pretrain-v4-rate --eval-data tokens/pretrain-v1 \
    --quant-step 0.01 --export checkpoints/v4-inference/quantized.npz
python3 chat.py --model checkpoints/v4-inference/quantized.npz \
    --prompt "O dia está" --beam-width 32 --max-new-tokens 12 --show-beams 10
```

O tokenizer original é copiado para a pasta de exportação e verificado
por hash. Não sobrescrevemos arquivos. O chat reconstrói tensores float32
para inferir, então a redução é em armazenamento, não uma promessa de
aceleração de CPU ou VRAM. O arquivo quantizado não possui momentos AdamW.

## 5. Paridade: generalização para novos comprimentos

```bash
python3 -m educational_numpy.parity_benchmark \
    --modes none rate quant variational --steps 1000 \
    --train-examples 4096 --eval-examples 1024 \
    --max-train-length 20 --max-test-length 40
```

Gera entradas binárias balanceadas e treina o Transformer causal a prever
o bit de paridade após "=". Todos os modos usam a mesma seed, conjunto de
treino fixo, arquitetura e sorteio de minibatches. Mede acurácia no
vocabulário completo e escolha binária 0/1, em exemplos de treino,
comprimentos conhecidos e comprimentos inéditos (OOD). O conjunto de
comprimento conhecido é gerado com outra seed, mas pode conter duplicatas
do treino, especialmente nos comprimentos curtos. O XOR clássico é um
teste de sanidade, não um modelo Transformer compilado. Este teste não é
um benchmark de português nem uma reprodução da paridade do paper.

## 6. Retomada e testes

```bash
python3 -m educational_numpy.train_v4 --data tokens/pretrain-v1 \
    --output checkpoints/pretrain-v4-rate --steps 13000 --resume
```

O estado V4 guarda pesos, parâmetros auxiliares (prior/posterior),
momentos AdamW, scheduler e contadores. Se estender além do horizonte
original, continua com LR mínimo. Não muda hiperparâmetros silenciosamente.
Use outra pasta e --init-from para importar apenas médias/pesos, ou
--arch-from para treinar do zero. O V3 permanece compatível e o modo none
da V4 reproduz sua trajetória numérica.

```bash
OPENBLAS_NUM_THREADS=1 python3 -m unittest discover -s tests -p 'test_numpy*.py' -v
python3 scripts/smoke_numpy_v4.py
```

Os testes verificam gradientes analíticos por diferenças finitas,
acumulação variacional ponderada, round-trip quantizado, partição OOD,
retomada bit-a-bit no ambiente de teste e equivalência com V3. Os smokes
usam corpus sintético temporário; qualidade/ganhos não foram demonstrados
no corpus de português do usuário.
