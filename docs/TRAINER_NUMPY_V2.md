# Trainer NumPy V2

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
| `all` | Todos os tokens reais seguintes, incluindo papéis e EOS. |
| `assistant` | Conteúdo de todas as respostas e EOS final; perguntas são contexto. |
| `weighted` | Respostas/EOS com peso 1; demais alvos reais com `--user-weight` (padrão 0.3). |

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

`--patience 3` encerra após três avaliações consecutivas sem melhora.
0 desativa esse recurso. Accuracy é acerto de próximo token com a resposta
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
UTF-8 incremental, checkpoints sem pickle e retomada. Não provam capacidade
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
