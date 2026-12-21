# Trainer NumPy V3

A versão [V4 experimental — MDL](TRAINER_NUMPY_V4.md) adiciona objetivos de
compressibilidade, exportação quantizada e benchmark de paridade. O V3 continua disponível.

Backend totalmente NumPy. Preserva o treinador V2, os pesos existentes e o
tokenizer_v4.json original. Não exige PyTorch, outro dataset ou retokenização.
O formato do checkpoint V3 guarda scheduler e contadores, além dos pesos e
momentos AdamW. O `chat.py` carrega modelos V1, V2 e V3.

## 1. Atualizar e continuar o modelo de pré-treino atual

```bash
git pull origin main
python3 -m educational_numpy.train_v3 \
    --data tokens/pretrain-v1 \
    --init-from checkpoints/pretrain-v1/best.npz \
    --output checkpoints/pretrain-v3 \
    --steps 1500 --schedule-steps 1500 \
    --lr 0.0003 --min-lr 0.00003 --warmup-steps 50 \
    --batch-size 4 --grad-accum-steps 2 --dropout 0.1 \
    --eval-every 100 --eval-batches 32 --patience 5 \
    --save-every 100 --keep-every 500 \
    --generate-every 200 --sample-max-new-tokens 24
```

Este é um experimento de refinamento, não uma garantia de melhoria.
A arquitetura é recuperada do checkpoint. `--init-from` importa pesos (não
momentos do AdamW), inicia a nova contagem de passos em zero e cria nova pasta.
A validação inicial mede os pesos importados **antes** de qualquer atualização,
e `best.npz` pode continuar apontando para o passo zero. Não sobrescreva a
pasta antiga. O dataset permanece com o mesmo vocabulário e os mesmos hashes.
Os outros hiperparâmetros usam os defaults V3 ou os argumentos explícitos.
Para comparação exata com uma métrica antiga, use as mesmas configurações
de amostragem, tamanho de batch de validação e seed; a validação inicial e
posterior do V3 usam a mesma amostra entre si.

## 2. Learning rate e retomada

- `--lr`: pico da taxa de aprendizado.
- `--lr-schedule cosine` (padrão): decaimento cosseno até `--min-lr`.
- `--warmup-steps`: aquecimento linear; padrões até 100 updates ou 10% do horizonte.
- `--min-lr`: piso absoluto (padrão 10% de --lr).
- `--lr-schedule constant`: taxa constante após warmup.
- `--schedule-steps`: horizonte fixo; por padrão, o valor inicial de --steps.

Todos os passos são updates do AdamW, não microbatches. Após o horizonte,
o cosine mantém o piso; não estende ou reinicia o decaimento silenciosamente.
Para planejar 5.000 updates, executar os primeiros 1.000 e depois retomar,
inicie com `--steps 1000 --schedule-steps 5000`.

Retomada do último checkpoint V3 (total acumulado):

```bash
python3 -m educational_numpy.train_v3 \
    --data tokens/pretrain-v1 \
    --output checkpoints/pretrain-v3 \
    --steps 2000 --resume
```

Esse exemplo continua o horizonte original de 1.500 updates e, depois
dele, usa o LR mínimo. Se quiser alterar LR, dropout ou outras configurações
de treino, use `--init-from` com outra pasta. Resume V3 restaura AdamW,
configuração do scheduler, passo, LR anterior, best/stale e contadores.
As sementes são derivadas do passo, microbatch e finalidade, de forma
independente da avaliação/geração. As trajetórias de pesos foram verificadas
em treino interrompido vs contínuo. Ao terminar fora da cadência de
`--eval-every`, a medição final (`report_only: true` no log) não altera
`best.npz` nem a paciência; `last.npz` ainda é salvo. Se quiser que o passo
final concorra a melhor checkpoint, use um `--eval-every` que o inclua desde
o início. Early stopping pode encerrar antes de `--steps`. A retomada de um
checkpoint antigo conserva o histórico salvo nele, inclusive se ele tiver
registrado uma validação final extra.

## 3. Gradient Accumulation

`--batch-size 4 --grad-accum-steps 2` processa dois microbatches de 4
sequências e realiza um update com batch efetivo de 8 sequências.
Cada grafo é retropropagado separadamente. O gradiente é ponderado pela
massa real de alvos supervisionados, inclusive no modo assistant/weighted
com padding. O clipping e AdamW ocorrem uma vez por update, depois da
acumulação. Não é necessariamente mais rápido; permite batch efetivo maior
sem manter as ativações de todos os microbatches simultaneamente na memória.

## 4. Dropout

`--dropout 0.1` aplica dropout invertido de 10% às saídas dos ramos
residuais de Self-Attention e Feed-Forward durante treino. Não apaga
permanentemente neurônios nem muda as dimensões. Use `--dropout 0` para
desativar. Validação, geração e chat usam dropout desligado.

## 5. Regularização experimental do tokenizer (V5)

O arquivo `tokenizer_v5.py` não treina um novo vocabulário. Ele divide
aleatoriamente alguns tokens existentes em sub-tokens/bytes do mesmo
vocabulário V4. O texto e os IDs especiais são preservados pela operação
de divisão. Nenhum arquivo do dataset é editado. É uma regularização
experimental (não BPE-dropout completo); padrão desligado.

Para testar separadamente, inicie outra execução da mesma origem e com
os mesmos argumentos, mas troque a pasta de saída e acrescente:

```bash
--subword-dropout 0.05
```

0.05 é uma chance de 5% por token elegível. As divisões são limitadas
pelo contexto: conversas são preservadas inteiras, descartando expansões
que não cabem. Em janelas packed, expandir tokens move a fronteira direita
da janela; o sufixo excedente fica fora daquela amostra de treino, sem
alterar o arquivo original. A validação e a inferência mantêm a segmentação
canônica V4. É possível que a regularização piore resultados; compare
as duas execuções. Bits por byte e época por bytes ajudam a interpretar
mudanças de segmentação.

## 6. Logs e métricas

`metrics.jsonl` contém eventos start/resume, train, validation e generation.

- `lr`: taxa realmente usada no update.
- `real_targets`: número de alvos não-PAD daquele update, somando microbatches.
- `seen_targets`: total acumulado na nova execução V3.
- `epochs_equivalent`: total de alvos / alvos canônicos disponíveis no treino.
- `byte_epochs_equivalent`: bytes textuais dos alvos / bytes do corpus elegível.
- `all_loss`: NLL média por token real; `all_perplexity` = exp(all_loss).
- `all_bits_per_byte`: soma das NLL (incluindo custo dos especiais) /
  ln(2) / quantidade de bytes de texto UTF-8 dos alvos.
- `all_text_bits_per_byte`: exclui NLL dos tokens especiais do numerador.
- Métricas `assistant_*`: mesma definição, apenas sobre alvos do assistente
  (EOS final inclui custo, sem bytes textuais).
- Bytes especiais e padding têm tamanho zero. Uma métrica sem denominador
  válido não é exibida.

As épocas são **equivalentes**, não passagens ordenadas pelo dataset:
as janelas são amostradas com reposição. Com segmentação alternativa,
os alvos podem representar menos bytes, por isso registre ambas as épocas.
Para conversas, o denominador usa somente as conversas que cabem no contexto.
A validação usa as janelas/conv existentes e teacher forcing, sem filtro
UTF-8 dos logits e sem dropout. Métricas de janelas sobrepostas contam
ocorrências; não são compressão de cada byte único do arquivo. Em modo
packed, `--eval-batches 0` percorre todas as janelas e pode ser caro.
O melhor checkpoint ainda é escolhido pela loss de validação all ou
assistant conforme o formato.

## 7. Geração automática

O V3 registra exemplos fixos no passo zero, a cada `--generate-every`
updates e ao terminar. O padrão é 500; use 0 para desativar. Por padrão,
usa greedy e prompts de pré-treino ou conversa conforme o dataset.

Personalize no comando inicial, por exemplo:

```bash
--sample-prompt "O dia está" \
--sample-prompt "A criança brinca" \
--sample-beam-width 4 \
--sample-max-new-tokens 24
```

Isso é acompanhamento qualitativo, não benchmark de respostas corretas.
Os exemplos usam inferência sem dropout, com filtro UTF-8.
Prompts maiores que o contexto são registrados como não executados.
A geração não altera pesos, RNG de treinamento nem a seleção de best.

## 8. Testar, comparar e verificar

```bash
python3 chat.py --model checkpoints/pretrain-v3 --eval-data tokens/pretrain-v1
python3 chat.py --model checkpoints/pretrain-v3 --prompt "O dia está" \
    --beam-width 32 --max-new-tokens 12 --show-beams 10
python3 chat.py --model checkpoints/pretrain-v3 --prompt "O dia está" \
    --predict-words 20 --word-beam-width 256 --word-max-tokens 12
```

`chat.py --eval-data` também mostra perplexidade e bits por byte para
checkpoints V1/V2 compatíveis. Para avaliar dois checkpoints nas mesmas
janelas, use a mesma seed, batch de validação e quantidade de batches.

Testes:

```bash
python3 -m unittest discover -s tests -p 'test_numpy*.py' -v
python3 scripts/smoke_numpy_v3.py
```

O smoke usa apenas corpus sintético temporário, verifica importação V2,
retomada V3 com estado e pesos idênticos, acumulação, dropout, regularização,
logs de geração e treino de conversas. Não mede a capacidade linguística
do seu checkpoint real.
