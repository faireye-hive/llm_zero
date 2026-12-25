# LLM Modular do Zero

Transformer causal em português com tokenizador próprio. Para estudar o
backpropagation e treinar em CPU, instale apenas
`python3 -m pip install -r requirements-numpy.txt`. Os pesos são gerados localmente.

| Objetivo | Ponto de partida |
|---|---|
| Treinar perguntas e respostas, chat, código e raciocínio | [Oficina V5 completa](docs/OFICINA_V5.md) |
| Comparar a base com o ajuste de chat | [Métricas e testes de habilidades](docs/OFICINA_V5.md#comparacao) |
| Abrir a V5 na nuvem | [Google Colab](https://colab.research.google.com/github/faireye-hive/llm_zero/blob/14722b62fa22140b12972826b20b99d6c46c41cc/notebook/v5_colab.ipynb) · [Kaggle](notebook/v5_kaggle.ipynb) |
| Preparar texto, treinar e ajustar conversas | [Guia de português](docs/PRETREINO_CONTINUACAO.md) |
| Testar recursão, currículo e generalização | [Trainer NumPy V5](docs/TRAINER_NUMPY_V5.md) |
| Reproduzir os experimentos de compressão | [Trainer NumPy V4](docs/TRAINER_NUMPY_V4.md) |
| Treinar com PyTorch em GPU | [Notebook do Kaggle](notebook/treino_llm_100m_kaggle.ipynb) |
| Entender a implementação original | [Estrutura dos arquivos](#1-estrutura-dos-arquivos) |

## V5 experimental em CPU

Para usuários com tokens de pré-treino prontos, este atalho inicia pesos novos
e conserva os checkpoints anteriores.

```bash
bash scripts/run_v5.sh tokens/pretrain-v1 checkpoints/pretrain-v5
python3 chat.py --model checkpoints/pretrain-v5 --prompt "A padaria fica" --max-new-tokens 24
```

O atalho ativa pesos compartilhados e contexto crescente. O MDL, a parada
por token e a esparsidade começam desligados. O [guia V5](docs/TRAINER_NUMPY_V5.md)
explica como isolá-los em experimentos e como reservar um teste independente.
O treinamento em texto aprende continuações. Para perguntas e respostas,
use o ajuste de conversas com o mesmo vocabulário.

## Compatibilidade com V2 e chat.py

O treinador NumPy V2 permite reproduzir os experimentos anteriores com
conversas independentes, loss all/assistant/weighted, validação periódica,
early stopping e checkpoints retomáveis.

```bash
python3 -m educational_numpy.train_v2 --data tokens/chat-v1 \
    --output checkpoints/chat-v2 --steps 300 --loss-mode assistant \
    --context 64 --eval-every 50 --save-every 50 --patience 3
python3 chat.py --model checkpoints/chat-v2 --chat "Que dia é hoje?"
```

O primeiro comando requer que o dataset tenha sido preparado (veja seção 5A).
O segundo carrega automaticamente o melhor checkpoint V2; também aceita pesos V1.
Consulte [docs/TRAINER_NUMPY_V2.md](docs/TRAINER_NUMPY_V2.md) para comandos
completos, retomada, comparação de modos de loss e avaliação.
Os comandos V1 abaixo continuam disponíveis para fins didáticos.

## 1. Estrutura dos arquivos

```text
llm-modular/
├── tokenizer_v4.py        # tokenizador híbrido existente
├── config.py              # configuração da arquitetura
├── model/
│   ├── embedding.py       # IDs -> vetores
│   ├── normalization.py   # RMSNorm
│   ├── rope.py            # posição rotativa
│   ├── attention.py       # atenção causal
│   ├── feed_forward.py    # SwiGLU
│   ├── transformer.py     # blocos com residual
│   ├── lm_head.py         # saída com pesos compartilhados
│   └── llm.py             # rede e geração
├── split_dataset.py       # separação de treino e validação
├── prepare_dataset.py     # encode e memmap binário
├── prepare_chat_dataset.py # JSONL de conversas + tokens de papel
├── data.py                # lotes, alvos deslocados
├── runtime.py             # CPU, CUDA, DDP, precisão
├── checkpoint.py          # serialização e carregamento
├── train.py               # treinamento e resume
├── benchmark.py           # validação
├── inference.py           # geração
├── educational_numpy/
│   ├── autograd.py         # derivadas implementadas na mão
│   ├── model.py            # Transformer NumPy
│   ├── optimizer.py        # AdamW na mão
│   ├── train.py            # treino didático
│   └── inference.py        # carrega pesos NPZ e gera
├── scripts/
│   ├── make_demo.py
│   └── smoke_test.py
├── tests/
├── dataset/
├── tokens/
├── checkpoints/
├── requirements.txt
├── requirements-numpy.txt
├── META.md
├── TESTES.md
└── README.md
```

## 2. Dois caminhos de estudo

| | PyTorch (principal) | NumPy (didático) |
|---|---|---|
| Tensor e operações matriciais | PyTorch | NumPy |
| Backpropagation | Autograd do framework | Nosso código em autograd.py |
| Arquitetura | Decoder-only, causal | Mesma ideia, modelos pequenos |
| GPU e duas GPUs | CUDA/DDP | Não |
| Treino real grande | Recomendado | Muito mais lento |
| Checkpoints retomáveis | Sim | Apenas exportação dos pesos |
| Teste de derivadas | Referência | Diferenças finitas + paridade com PyTorch |

NumPy usa bibliotecas matemáticas para multiplicações de matrizes, mas não usa
uma biblioteca de redes neurais nem autograd externo. Se quiséssemos descer
mais um nível, implementaríamos também operações matriciais em Python/C/CUDA;
isso é uma etapa de pesquisa distinta, não necessária para entender o
backpropagation.

### 2A. Começar **sem PyTorch**

No Linux, use uma pasta nova ou extraia o ZIP junto à sua pasta existente
para evitar sobrescrever o tokenizador anterior. A partir da raiz do projeto:

```bash
python3 -m venv .venv-numpy
source .venv-numpy/bin/activate
python -m pip install --no-cache-dir -r requirements-numpy.txt
python -m educational_numpy.train --steps 150 --output checkpoints/didatico-01
```

Isso usa o pequeno corpus DEMO do tokenizador. Você verá o loss e o gradiente
calculados à mão. O modelo padrão NumPy tem dimensão 32, duas camadas, quatro
heads, FFN 64, contexto 32 e vocabulário aprendido no corpus demo.

```bash
python -m educational_numpy.inference \
  --model checkpoints/didatico-01 --prompt "Bom dia," --max-new-tokens 40
```

Para estudar derivadas sem instalar PyTorch:
```bash
python -m unittest discover -s tests -p test_numpy.py -v
```

Para seguir a matemática, leia nesta ordem: `autograd.py` (gradientes),
`model.py` (Embedding, RMSNorm, Q/K/V, RoPE, atenção causal, SwiGLU e LM Head),
`optimizer.py` (momentos AdamW) e `train.py` (next-token loss).
Os pesos exportados são `weights.npz`, `config.json`, o tokenizador e metadados.
Não há estado de otimizador/retomada no backend NumPy.

### 2B. Instalação do backend principal

Em outro ambiente virtual (para CPU, PyTorch pode ser instalado pelo índice CPU):
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --no-cache-dir numpy
python -m pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

Para GPU NVIDIA, use o PyTorch CUDA compatível com seu sistema/driver,
em vez do pacote CPU. No Kaggle, normalmente PyTorch já está instalado; não
substitua o pacote CUDA funcionando por CPU. O projeto foi desenvolvido
com PyTorch 2.6 e requer PyTorch >=2.4 e NumPy >=1.24; Python 3.10+.
Em máquinas com pouco espaço, mantenha o ambiente virtual na pasta do
projeto (ou disco com espaço) e use `--no-cache-dir`.

```bash
python -m pip install --no-cache-dir -r requirements.txt
python -m unittest discover -s tests -v
python scripts/smoke_test.py
```

O smoke test usa diretórios temporários e executa o pipeline completo: corpus
sintético, split, treinamento do tokenizador, preparação binária, treino,
resume, verificação de equivalência dos pesos, benchmark e geração. Não
deixa pesos na sua pasta de checkpoints.

## 3. Preparar o corpus real (mesmos dados para os dois backends)

Coloque os textos próprios ou licenciados em `dataset/corpus.txt`, UTF-8.
Uma linha não vazia representa um documento; se seu dataset real tem outra
estrutura, converta antes. Remova lixo, duplicatas aproximadas, dados
sensíveis e documentos indevidos. Use variedade de textos em PT-BR.

### Conferir palavras raras e remover duplicatas

Os dois utilitários só precisam de Python 3 e aceitam TXT (uma frase por
linha) ou JSONL (campo `text`).

```bash
# Consulte a frequência no treino já separado. Mostra 1, 2, 3 e 4 por padrão.
python scripts/contar_palavras.py dataset/split-v1/train.txt --examples 2 | less
# Exporte todas as palavras dessas faixas, sem copiar frases para a planilha.
python scripts/contar_palavras.py dataset/split-v1/train.txt --summary-only --examples 0 --tsv raras.tsv
```

O contador preserva acentos e soma maiúsculas e minúsculas. Mostra tanto o
número de ocorrências como o de linhas distintas; três repetições numa única
linha não são três contextos diferentes.

Para limpar frases repetidas antes de dividir um TXT, simule primeiro:

```bash
python scripts/deduplicar_frases.py pre.txt --dry-run
python scripts/deduplicar_frases.py pre.txt --output pre-sem-duplicatas.txt
```

O limpador mantém a primeira ocorrência na ordem original e não sobrescreve
nenhum arquivo. Compara após normalizar Unicode e espaços, sem ignorar
acentos, pontuação ou maiúsculas. Use `--ignore-case` só se quiser juntar
variações de maiúsculas e minúsculas. Ele não detecta paráfrases. Em JSONL,
a primeira ocorrência mantém os metadados; se você depende de `source_id`
para a divisão agrupada, use o JSONL original com `split_dataset.py
--input-format jsonl --deduplicate` em vez de limpar antes.

Se você gerou uma cópia limpa, use-a como entrada da divisão abaixo.

Divida o corpus para que o vocabulário **não veja a validação**:

```bash
python split_dataset.py dataset/corpus.txt \
    --output dataset/split-v1 --val-fraction 0.10 --seed 42
```

A divisão é reproduzível e agrupa documentos pela chave normalizada por
padrão, colocando duplicatas no mesmo lado. Ela mantém todas as ocorrências
a menos que se use `--deduplicate`. Não detecta paráfrases. Em datasets
pequenos, a proporção efetiva pode diferir; se a validação ficar vazia, use
mais documentos. Se você tiver uma divisão externa já pronta, use
diretamente os dois arquivos.

Para praticar sem corpus real, crie um TXT sintético:
```bash
python scripts/make_demo.py
```
Substitua `dataset/corpus.txt` por `dataset/demo.txt` na etapa de split.

## 4. Treinar o tokenizador e congelar seus IDs

```bash
python tokenizer_v4.py selftest
python tokenizer_v4.py train dataset/split-v1/train.txt \
    --vocab-size 8192 --min-freq 2 --max-words 5 \
    --output dataset/split-v1/tokenizer_v4.json
python tokenizer_v4.py encode "Bom dia, como você está?" \
    --model dataset/split-v1/tokenizer_v4.json
python tokenizer_v4.py benchmark dataset/split-v1/val.txt \
    --model dataset/split-v1/tokenizer_v4.json
```

O limite é 8.192, mas o tamanho efetivo pode ser menor se faltar
candidatos que atinjam a frequência mínima. A rede usa esse tamanho real.
A V4 continua sendo experimental: contagens de candidatos em RAM, DP/Trie
para segmentação e ganho estimado pelo treinamento, não ótimo global do
vocabulário. Comece por 1–10 MB; meça tempo/RAM antes de crescer. Mantenha
o mesmo JSON para qualquer checkpoint treinado: IDs trocados invalidam
embeddings e camada de saída.

## 5. Gerar os tokens binários

```bash
python prepare_dataset.py \
    --train dataset/split-v1/train.txt \
    --val dataset/split-v1/val.txt \
    --tokenizer dataset/split-v1/tokenizer_v4.json \
    --output tokens/ptbr-v1
```

A saída é uma pasta nova com `train.bin`, `val.bin`, `manifest.json` e
uma cópia do tokenizador. Cada ID usa 4 bytes (uint32 little-endian). Cada
linha não vazia recebe BOS (257) e EOS (258), e preserva seu terminador
original. Janelas consecutivas podem atravessar documentos, separados por
esses marcadores; não usamos máscara de fronteiras nesta V1. A rotina
confere a reconstrução e registra hashes SHA-256. Ao treinar, os arquivos
são lidos por memory mapping. Não é necessário tokenizar a cada passo.

No aprendizado causal, para uma janela `[BOS, 100, 200, EOS]`, temos
entrada `[BOS,100,200]` e alvo `[100,200,EOS]`. A loss é cross-entropy
sobre todos os alvos.


### 5A. Dados de conversas em JSONL (perguntas e respostas)

Para datasets com um objeto JSON por linha, no formato:

```json
{"messages":[{"role":"user","content":"Bom dia!"},{"role":"assistant","content":"Bom dia! Como posso ajudar?"}]}
```

use `prepare_chat_dataset.py` no lugar das etapas 3–5:

```bash
python prepare_chat_dataset.py dataset/conversas.jsonl \
    --output tokens/chat-v1 \
    --vocab-size 1024 --min-freq 2 --val-fraction 0.10 --keep-splits
```

Cada conversa recebe BOS (257), USER (259), ASSISTANT (260) e EOS (258).
O sistema opcional usa SYSTEM (261). A sintaxe JSON não é tokenizada;
o conteúdo textual é preservado. A divisão agrupa a primeira pergunta por caixa,
espaços e composição Unicode. Só a chave de agrupamento é normalizada. O
vocabulário aprende exclusivamente a partir do treino. Separe paráfrases por
assunto antes de criar um teste externo.
Para um corpus maior, experimente `--vocab-size 8192`.
Para preservar os IDs de um modelo pré-treinado, use
`--existing-tokenizer caminho/tokenizer_v4.json` em vez de criar outro vocabulário.

A saída contém `train.bin`, `val.bin`, `tokenizer_v4.json` e
`manifest.json`, compatíveis com os trainers existentes.
A opção `--keep-splits` também grava as divisões JSONL para auditoria local.
Não publique datasets privados ou checkpoints no repositório.

Para testar o fluxo em CPU com um conjunto pequeno, use uma pasta nova.
O comando inicia pesos aleatórios. Se você tem uma base pronta, siga o
[ajuste com o mesmo tokenizador](docs/OFICINA_V5.md#chat).

```bash
python3 -m educational_numpy.train_v5 --data tokens/chat-v1 \
    --steps 500 --dim 32 --layers 2 --heads 4 --hidden-dim 64 \
    --context 128 --batch-size 4 --loss-mode assistant --sampling conversation \
    --output checkpoints/chat-teste
python3 chat.py --model checkpoints/chat-teste --chat "O que faz free -h?"
```

Nos dados novos, cada resposta ensina o modelo a prever EOS. O histórico
mantém os papéis originais. Os dados antigos preservam a política de fim de
conversa. Veja [compatibilidade e retomada](docs/OFICINA_V5.md#chat).

## 6. Escolher tamanho e fazer o primeiro treinamento

Modelo: Transformer decoder-only, RMSNorm pré-residual, atenção
causal com RoPE, SwiGLU, embeddings e LM head compartilhados, sem biases
nas projeções. Parâmetros calculados (vocabulário real de 8.192):

| Perfil | dim | layers | heads | hidden | context | Parâmetros |
|---|---:|---:|---:|---:|---:|---:|
| Didático PyTorch | 32 | 2 | 4 | 64 | 32 | 282.784 |
| Compacto | 128 | 4 | 4 | 384 | 256 | 1.901.696 |
| Padrão | 256 | 8 | 8 | 768 | 512 | 8.917.248 |

O contexto não altera a contagem de pesos aprendidos (RoPE usa buffers).
As matrizes da saída/embedding pesam: vocab_size × dim. Menos tokens
por frase não garantem melhor aprendizagem; o objetivo é comparar.

### Teste pequeno CPU, usando o corpus sintético

```bash
python train.py --data tokens/ptbr-v1 --out checkpoints/teste-cpu \
    --steps 30 --device cpu --threads 2 \
    --dim 32 --layers 2 --heads 4 --hidden-dim 64 --context 16 \
    --batch-size 2 --grad-accum 2 --warmup 5 \
    --eval-every 10 --save-every 10 --eval-batches 2 --log-every 1
```

Se a validação tiver menos de `context+1` tokens, reduza o contexto ou
aumente o dataset. Este caminho usa os arquivos gerados nas etapas 3–5
e grava um checkpoint real, mas não produzirá uma IA competente em 30 passos.

### Experimento inicial padrão, uma GPU

```bash
python train.py --data tokens/ptbr-v1 --out checkpoints/ptbr-v1 \
    --steps 10000 --device cuda --precision auto \
    --context 512 --batch-size 8 --grad-accum 4 \
    --lr 0.0003 --warmup 100 --eval-every 200 --save-every 200
```

A precisão auto usa BF16 quando a GPU suporta nativamente; caso contrário,
FP32. Pode solicitar `--precision fp16` explicitamente com CUDA, com
GradScaler; nesta V1, gradiente não finito aborta para preservar o último
checkpoint (não há recuperação automática de overflow). Se faltar VRAM,
diminua batch por GPU ou contexto. A atenção usa SDPA do PyTorch; o kernel
efetivo depende do hardware e versão. Não há KV cache na V1.

Por passo, tokens = batch_size × grad_accum × context × número de GPUs.
10000 passos com batch 8, acumulação 4 e contexto 512 em uma GPU equivalem a
163,84 milhões de apresentações de tokens, incluindo repetições, não
necessariamente tokens diferentes. Não é indicação de qualidade final.

### Duas GPUs no Kaggle

Selecione acelerador de duas GPUs, disponibilize o projeto e o corpus (ou
os tokens preparados) no notebook, execute na pasta do projeto em área
gravável, como /kaggle/working. Confirme `torch.cuda.device_count()` = 2.
No terminal/célula shell:

```bash
torchrun --standalone --nproc_per_node=2 train.py \
    --data tokens/ptbr-v1 --out checkpoints/kaggle-v1 \
    --steps 10000 --device cuda --precision auto \
    --batch-size 8 --grad-accum 4 --context 512 \
    --lr 0.0003 --warmup 100 --eval-every 200 --save-every 200
```

No notebook, prefixe com `!` ou use célula `%%bash`. Cada processo usa uma
GPU; DDP sincroniza gradientes, inclusive com acumulação. Batch 8 significa
8 por GPU; com duas GPUs e acumulação 4 temos batch efetivo de 64 janelas.
Para manter o batch efetivo de uma GPU, use grad-accum 2 no treino de duas.
A retomada exige a mesma configuração, inclusive world_size. Só rank 0
faz validação e salva checkpoints; mantenha eval-batches moderado.
Copie a pasta de checkpoints e os tokens/manifestos para armazenamento
persistente antes do fim da sessão. Não há upload automático para Hugging
Face nesta versão; não coloque tokens de acesso no código.

## 7. Checkpoints e retomada

A pasta de saída contém:
- `last.pt`: passo mais recente salvo, pesos, AdamW, scaler, config, hashes
  do dataset, melhores métricas e estado necessário à retomada.
- `best.pt`: checkpoint com menor loss de validação observada.
- `metrics.jsonl`: eventos de treino e validação (loss, LR, grad_norm,
  tokens_seen, taxa acumulada de tokens/s e peak_vram_gib quando CUDA).
- `run.json`: configuração registrada.
- `tokenizer_v4.json`: cópia exata do tokenizador.

Salvamento usa arquivo temporário mais troca atômica do nome. Um
encerramento inesperado pode perder os passos desde o último checkpoint.
A retomada repete o mesmo comando com `--resume` e um novo total em
`--steps`, por exemplo 20000. Repita todas as opções que mudam o modelo,
otimizador e lotes. O mesmo vale para torchrun.

```bash
python train.py --data tokens/ptbr-v1 --out checkpoints/ptbr-v1 \
    --steps 20000 --device cuda --precision auto \
    --context 512 --batch-size 8 --grad-accum 4 \
    --lr 0.0003 --warmup 100 --eval-every 200 --save-every 200 --resume
```

A LR padrão cresce no warmup e depois fica constante. Opcionalmente
use `--decay-steps 10000` para cosine até `--min-lr-ratio 0.1`;
escolha esse horizonte no início e mantenha-o ao retomar.
Amostras usam gerador indexado por passo/rank e não dependem do timing
da validação. No teste CPU a retomada foi bit a bit igual à execução
contínua; isso não garante identidade entre hardware, versões ou kernels
diferentes. Métricas de tentativas interrompidas podem repetir passos.
Não carregue checkpoints de origens desconhecidas.

## 8. Avaliar e gerar texto

```bash
python benchmark.py --checkpoint checkpoints/ptbr-v1/best.pt \
    --data tokens/ptbr-v1 --batches 32 --batch-size 8 --device auto
python inference.py --checkpoint checkpoints/ptbr-v1/best.pt \
    --prompt "O Brasil é um país que" --max-new-tokens 100 \
    --temperature 0.8 --top-k 50
```

Temperatura 0 seleciona greedy (maior logit). O checkpoint inclui o hash
do tokenizador e o programa recusa vocabulário incompatível. O EOS encerra
geração e os demais tokens especiais são suprimidos. Tokens de bytes
gerados pelo modelo podem formar UTF-8 inválido; a inferência usa U+FFFD
nesses casos. O prompt original é preservado. A geração usa janela
deslizante e recalcula o contexto completo por token; não possui cache KV.

Perplexidade = exp(loss) (com proteção para números extremos). Compare
apenas perplexidade de modelos com o mesmo tokenizador e amostragem;
para vocabulários distintos, prefira bits/byte em um corpus equivalente
e avaliações de qualidade textual. O benchmark usa janelas amostradas, não
uma avaliação exaustiva dos tokens da validação.

## 9. NumPy com seus próprios dados (sem PyTorch)

As etapas 3 a 5 requerem apenas Python e NumPy. Depois, no .venv-numpy:

```bash
python -m educational_numpy.train --data tokens/ptbr-v1 \
    --dim 32 --layers 2 --heads 4 --hidden-dim 64 --context 32 \
    --batch-size 4 --steps 100 --output checkpoints/numpy-ptbr-v1
```

Para NumPy, prefira vocabulário e dataset pequenos inicialmente; os logits
têm tamanho batch × contexto × vocabulário. O motor de autograd possui
as operações necessárias ao Transformer, não é um framework geral. A
geração e o treino são CPU. A versão NumPy não inclui treino distribuído,
precisão mista, otimização de memória ou retomada de AdamW.

## 10. Validação de implementação e limites

Os testes incluídos verificam:
- Tokenizador: round-trip, fallback Unicode, DP ótimo, vocabulário estável.
- Dataset: split sem duplicatas cruzadas, alvos deslocados, checksum.
- Rede: contagem exata de parâmetros, causalidade, RoPE, RMSNorm,
  aprendizagem de um pequeno padrão e geração.
- NumPy: derivadas via diferenças finitas e redução da loss.
- Paridade NumPy/PyTorch: logits, loss e gradientes com pesos idênticos.
- Smoke: treino CPU, retomada, avaliação, inferência.

Os testes são técnicos, não provas de capacidade linguística. Os componentes
da V1 foram implementados do zero, sem pesos pré-treinados. As etapas de
modelo conversacional (SFT, preferência/alinhamento), KV cache, quantização,
exportação otimizada, MTP e planejamento latente ficam para depois de uma
base causal validada. Veja META.md para a sequência planejada.

Resultados executados neste desenvolvimento: [TESTES.md](TESTES.md).
**DDP está implementado, mas não validado:** os dois processos não
conseguiram inicializar o transporte de rede Gloo neste ambiente
restrito. CUDA e precisão mista também não foram testados aqui.
Valide primeiro em uma GPU e depois duas no Kaggle com poucos passos.

### Pipeline local para Ryzen 5 4600G

O script `scripts/run_ryzen4600g.sh` prepara um corpus TXT, separa treino e
validação, treina o tokenizador e inicia o pré-treino isolado por documento.
Por padrão usa o trainer **NumPy V4**, sem PyTorch. Ajuste a quantidade de
threads e passos conforme a sua máquina.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 STEPS=5000 bash scripts/run_ryzen4600g.sh dataset/pre-limpo.txt
python3 scripts/plot_metrics.py checkpoints/ptbr-ryzen4600g/metrics.jsonl
```

O script verifica o SHA-256 do corpus, a configuração do vocabulário e os
arquivos intermediários antes de reutilizar dados. Se o corpus mudar, o cache
estiver incompleto ou tiver sido criado antes desta versão, ele para antes
do treino. Para criar pastas novas sem apagar o treino anterior, escolha um
`RUN_ID` inédito. Caminhos definidos explicitamente têm prioridade.

```bash
unset SPLIT_DIR TOK_PATH TOKENS_DIR OUT_DIR
RUN_ID=portugues-02 VOCAB_SIZE=2048 STEPS=5000 bash scripts/run_ryzen4600g.sh dataset/pre.txt
```

As saídas ficam em `dataset/split-portugues-02`, `tokens/ptbr-portugues-02`
e `checkpoints/ptbr-ryzen4600g-portugues-02`. Para retomar um treino existente,
use o trainer correspondente com `--resume` e os tokens originais.

Use `BACKEND=torch` explicitamente se quiser o trainer PyTorch opcional, com
atenção por documento, loss ponderada, dropout e validação detalhada. Em ambos
os backends a geração suporta cache KV dentro do contexto, mantendo o caminho
sem cache para comparação (`chat.py --no-kv-cache` na geração normal).

O resumo de métricas funciona sem bibliotecas adicionais; `--png caminho.png`
requer matplotlib. Consulte [o roteiro de treino](docs/TREINO%20DOGEMINI.md)
para exemplos de retomada e inferência. Não publique corpus, tokens ou
checkpoints locais junto ao código. Checkpoints PyTorch de versões anteriores
podem ser importados com `--init-from` (novo otimizador/scheduler e validação);
não misture métricas de protocolos diferentes.
