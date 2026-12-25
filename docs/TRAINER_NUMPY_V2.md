# Trainer NumPy V2

O [Trainer NumPy V3](TRAINER_NUMPY_V3.md) acrescenta scheduler, acumulação,
dropout, regularização de segmentação e métricas; o V2 continua disponível.

Tudo funciona apenas com Python e NumPy. A V1 é preservada, incluindo o
carregamento de pesos antigos no novo `chat.py`.

## Atualizar e instalar

```bash
git pull origin main
python3 -m pip install --no-cache-dir -r requirements-numpy.txt
```

Se o dataset já foi preparado pelo `prepare_chat_dataset.py`, não é
necessário tokenizá-lo de novo. Use a mesma pasta, por exemplo `tokens/chat-v1`.

## Treinar conversas independentes

```bash
python3 -m educational_numpy.train_v2 \
    --data tokens/chat-v1 \
    --output checkpoints/chat-v2 \
    --steps 300 \
    --dim 32 --layers 2 --heads 4 --hidden-dim 64 \
    --context 64 --batch-size 4 \
    --loss-mode assistant \
    --eval-every 50 --save-every 50 --keep-every 100 \
    --patience 3
```

A pasta de saída deve ser nova. O modelo de exemplo possui 53.408 parâmetros
se o vocabulário tiver 1.024 tokens.

Por padrão, `--sampling auto` usa conversas independentes para dados
preparados pelo conversor JSONL e janelas concatenadas para textos comuns.
As fronteiras BOS/EOS e os papéis são lidos diretamente dos binários; não
é preciso ter salvo os JSONL da divisão. Conversas são preenchidas à
direita com PAD, que não participa da loss. O modelo não precisa ver
preenchimento futuro devido à máscara causal. Não há mistura entre
conversas nas janelas isoladas.

Se houver conversas com mais que context+1 tokens, o padrão é abortar
informando o maior contexto necessário. Aumente `--context` ou use
`--long-conversations skip` conscientemente: as conversas excluídas serão
contabilizadas separadamente no treino e na validação. Não truncamos
respostas silenciosamente. Contexto maior aumenta o custo da atenção.

### Modos de loss

| Modo | Alvos supervisionados |
|---|---|
| `all` | Todos os alvos válidos, incluindo os encerramentos. |
| `assistant` | Texto das respostas e EOS por turno nos dados novos. Perguntas ficam no contexto. |
| `weighted` | Respostas/EOS com peso 1; demais alvos reais com `--user-weight` (padrão 0.3). |

Dados antigos usam EOS apenas no fim da conversa. Consulte [as opções de compatibilidade](OFICINA_V5.md#chat).

O denominador da loss ponderada é a soma dos pesos, não a quantidade de
posições do lote. A loss contém gradientes próprios de NumPy, sem PyTorch.
Use o modo `all` para textos comuns; `assistant` e `weighted` requerem
conversas isoladas.

Para comparar modos, repita o comando num diretório novo e substitua
`--loss-mode assistant` por `--loss-mode all` ou por
`--loss-mode weighted --user-weight 0.3`. As três métricas de treinamento
não são diretamente comparáveis pois supervisionam conjuntos diferentes;
compare `assistant_loss` de validação no mesmo split.

### Validação, overfitting e checkpoints

A validação inicial ocorre no passo 0, e depois a cada `--eval-every`.
Os lotes são determinísticos. `--eval-batches 32` é o padrão; use 0 para
avaliar todas as conversas (ou todas as janelas no modo packed, que pode
custar caro). Valor positivo usa uma amostra sem reposição. Para conversa,
escolhemos `best.npz` pela loss média **dos alvos assistant** na validação;
no texto comum usamos `all_loss`.

`--patience 3` encerra após três avaliações programadas consecutivas sem
melhora. 0 desativa esse recurso. Se a execução terminar fora de um múltiplo
de `--eval-every`, a medição final sai no log com `report_only: true`, sem
alterar a paciência nem a escolha de `best.npz`. Os pesos finais ficam em
`last.npz`. Accuracy é acerto de próximo token com a resposta
real fornecida como contexto (teacher forcing), não acerto da resposta
gerada completa. Uma loss menor não garante uma resposta correta.

Arquivos criados:
- `best.npz`: melhor passo de validação (pode ser o passo 0, se não houver melhoria).
- `last.npz`: pesos e momentos do AdamW, passo e configuração para retomada.
- `step-00000100.npz`: checkpoints históricos quando `--keep-every 100`.
- `metrics.jsonl`: logs de treino e validação.
- `tokenizer_v4.json`: cópia exata do vocabulário usado.

O NPZ é salvo por troca atômica, sem pickle. Não remova o JSON ao mover os
pesos. O arquivo de cada checkpoint contém configuração, parâmetros,
momentos e identidade SHA-256 dos dados/tokenizador.

Para continuar (total acumulado, não passos adicionais):

```bash
python3 -m educational_numpy.train_v2 \
    --data tokens/chat-v1 --output checkpoints/chat-v2 \
    --steps 1000 --resume
```

Arquitetura, hiperparâmetros e modos são recuperados automaticamente.
Uma retomada recusa configurações/dados incompatíveis. Os intervalos
de salvamento/log e a meta total podem mudar. Para mudar modo de loss,
LR ou dataset, inicialize outro treino com `--init-from` e uma nova saída.
Isso conserva os pesos, mas reinicia AdamW. Preserva o tokenizer original
e exige arquitetura e vocabulário idênticos. Use isso para fine-tuning a
partir de pré-treino. Um encerramento abrupto pode perder os passos
posteriores ao último checkpoint.

## Testar o modelo: chat.py

```bash
python3 chat.py --model checkpoints/chat-v2 --chat "O que faz free -h?"
python3 chat.py --model checkpoints/chat-v2/last.npz --chat "Que dia é hoje?"
python3 chat.py --model checkpoints/chat-v1 --chat "O que faz free -h?"
```

Quando recebe uma pasta V2, escolhe best.npz, caindo para last.npz se
best estiver ausente. Também aceita a pasta antiga V1 e o arquivo
weights.npz. As perguntas recebem BOS, USER e ASSISTANT automaticamente.
Temperatura padrão 0 (greedy); para amostragem use por exemplo
`--temperature 0.7 --top-k 30 --max-new-tokens 64`.
A geração incremental restringe tokens a prefixos UTF-8 válidos e não
aceita EOS enquanto houver bytes pendentes. Se o limite interromper um
caractere, descarta somente o sufixo incompleto. Isso não conserta
repetições, frases erradas ou falta de conhecimento.

### Inspecionar probabilidades do próximo token

Não é preciso retreinar. Para ver os 10 melhores candidatos a cada passo:

```bash
python3 chat.py --model checkpoints/pretrain-v1 --prompt "O dia está" \
    --max-new-tokens 4 --show-probs 10
```

A opção também funciona com `--chat` e `--interactive`. Use
`--show-probs 2048` para listar todos os candidatos válidos de um
vocabulário de 2.048 IDs. Sem número, `--show-probs` mostra 10.
A coluna **P válida** é o softmax (temperatura 1) dos logits sobre
todos os tokens permitidos pelo filtro UTF-8, antes do top-k; "demais"
agrega a massa não exibida. Com temperatura 0, o maior logit é escolhido
deterministicamente. Com `--temperature 0.7 --top-k 30`, aparece também
**P amostra**, a distribuição efetivamente usada para sortear o token.
O asterisco marca a escolha, inclusive se não estiver entre os N melhores.
O percentual é de um token, não de uma palavra inteira nem da correção
da frase: tokens V4 podem ser bytes, caracteres, subpalavras, palavras ou
expressões. Espaços aparecem entre aspas e bytes incompletos em hexadecimal.
O relatório inclui EOS (fim do texto) e pode mostrar bytes descartados
quando o limite de geração interrompe um caractere. É enviado a stderr;
o texto gerado permanece em stdout.

### Beam Search: comparar caminhos

```bash
python3 chat.py --model checkpoints/pretrain-v1 --prompt "O dia está" \
    --max-new-tokens 4 --beam-width 8 --show-beams 8
```

Sem `--beam-width`, a geração já existente continua igual. Com largura 8,
mantemos até oito melhores caminhos, acumulando log P de cada token. O
resultado é o caminho de maior ranking encontrado; a busca não garante o
ótimo global. `--show-beams` lista os caminhos finais em stderr, inclusive
se terminaram em EOS ou apenas no limite. As porcentagens pertencem a
caminhos de IDs (não à frase somada sobre todas as segmentações).
`--show-probs 10` pode ser combinado com beam para inspecionar a trajetória
vencedora; um token escolhido pode não ser o maior localmente.

Por padrão, o ranking é log P acumulado. Isso favorece caminhos curtos,
inclusive EOS. Para experimentar o ranking normalizado use
`--length-penalty 0.6` (log P dividido por comprimento elevado a 0.6,
contando EOS quando presente). A probabilidade exibida permanece a
acumulada sem essa penalidade. A busca evita caracteres UTF-8 incompletos
sem renormalizar probabilidades; se esgotar os caminhos no limite,
retorna o último conjunto de prefixos completos encontrado.

### Prever palavras completas

```bash
python3 chat.py --model checkpoints/pretrain-v1 --prompt "O dia está" \
    --predict-words 10 --word-beam-width 32 --word-max-tokens 8
```

A busca considera todos os tokens válidos de cada caminho ativo, incluindo
bytes, caracteres, subpalavras, palavras e expressões. Soma a massa dos
caminhos distintos que produzem a mesma primeira palavra **completa**
(encerrada por separador não lexical ou EOS). Por exemplo, um token
`' bonito'` e uma sequência `' ' + 'bo' + 'ni' + 'to'` podem contribuir
para a mesma palavra se uma fronteira for encontrada. Espaços iniciais
são permitidos. Usa a definição Unicode de palavra `\w+` do tokenizer:
pontuação inicial, EOS antes da palavra ou emenda sem separador a uma
última palavra do prompt contam em "sem nova palavra inicial".
Palavras compostas por hífen podem ser divididas nessa definição.

A pesquisa é limitada em largura e profundidade. Portanto, cada massa
mostrada é um **limite inferior** da probabilidade da palavra, e não um
ranking exato nem uma distribuição renormalizada sobre os resultados
encontrados. O relatório separa demais palavras encontradas, caminhos
sem uma palavra inicial, massa podada e caminhos sem fronteira até
o limite. A soma dessas categorias e das palavras mostradas é 100%
(salvo arredondamento). Aumentar largura e profundidade reduz a massa
não investigada, ao custo de mais inferência. Não requer dicionário externo.

### Pontuar frases ou continuações específicas

```bash
python3 chat.py --model checkpoints/pretrain-v1 \
    --score "O dia está bonito." \
    --score "O dia está fechado." \
    --score "O dia está quente." \
    --score-eos
```

Para comparar somente as continuações do **mesmo contexto tokenizado**:

```bash
python3 chat.py --model checkpoints/pretrain-v1 \
    --score-prefix "O dia está" \
    --score " bonito." --score " fechado." --score " quente."
```

Preserve o espaço no início da continuação. Prefixo e texto são codificados
separadamente para não modificar os IDs já fornecidos ao modelo. O score
usa teacher forcing: fornece ao modelo os tokens do candidato e acumula
log P. Com `--score-eos`, inclui a chance de terminar naquele ponto.
A tabela mostra P do caminho, log P, número de tokens, NLL/token
e perplexidade (exp(NLL/token)). Ordena por log P acumulado;
frases mais curtas tendem a ser favorecidas. Use log P quando a
probabilidade ficar pequena demais para ser representada. O score usa
uma segmentação canônica pelo tokenizer; não soma todas as segmentações
alternativas e não indica a certeza factual ou gramatical de uma frase.
Os valores não são normalizados entre candidatos.

Os três modos de busca/diagnóstico são determinísticos, usam temperatura 1
para a distribuição de escores, sem top-k, e o mesmo filtro UTF-8 de
`--show-probs`. A configuração CLI mantém `--temperature 0` para esses
modos (não há sorteio). Eles não alteram os pesos, não exigem outro
tokenizer e não precisam de retreinamento. A distribuição filtrada
não é necessariamente idêntica à distribuição de loss de treinamento.

Modo interativo (cada pergunta é independente):
```bash
python3 chat.py --model checkpoints/chat-v2 --interactive
```
Digite sair para encerrar. Para modelo de pré-treino, use
`--prompt "O Brasil"` em vez de --chat. O modelo não tem relógio,
internet ou ferramentas externas; não sabe a data de hoje por si só.
Um prompt maior que o contexto é recusado em vez de cortar a pergunta.

Avaliar o conjunto inédito e gerar exemplos:
```bash
python3 chat.py --model checkpoints/chat-v2 --eval-data tokens/chat-v1 \
    --eval-batches 0 --examples 6
```

## Testes

```bash
python3 -m unittest discover -s tests -p 'test_numpy*.py' -v
python3 scripts/smoke_numpy_v2.py
```

Os testes verificam alinhamento do alvo, papéis múltiplos, padding,
gradientes ponderados por diferenças finitas, equivalência com CE padrão,
UTF-8 incremental, beam search, pontuação causal, massas de palavras sobre segmentações,
checkpoints sem pickle e retomada. Não provam capacidade
de linguagem geral.

### Experimento com o corpus pequeno de 102 conversas
Na execução de 300 passos, modo assistant, 96 treino/6 validação,
53.408 parâmetros, batch 4 e contexto 64:

| Passo | Loss assistant de validação |
|---:|---:|
| 0 | 6,9435 |
| 50 | 5,0217 |
| 100 | 4,7433 |
| 150 | 4,5401 |
| 200 | **4,5290** |
| 250 | 4,8291 |
| 300 | 4,8549 |

O melhor checkpoint ficou no passo 200; o modelo ainda produzia respostas
incoerentes e repetitivas. Isso demonstra o funcionamento da seleção de
checkpoints, não uma LLM já competente. Não publicamos o corpus ou pesos desse
experimento. O próximo passo é aumentar a diversidade de dados, fazer
pré-treino causal com textos licenciados e depois ajustar as respostas.
