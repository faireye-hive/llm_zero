# Treinar a LLM do Zero no Kaggle, Colab ou computador

| Quero aprender a… | Comece por |
|---|---|
| Rodar tudo com exemplos | [Abrir no Google Colab](https://colab.research.google.com/github/faireye-hive/llm_zero/blob/14722b62fa22140b12972826b20b99d6c46c41cc/notebook/v5_colab.ipynb) · [Notebook para Kaggle](../notebook/v5_kaggle.ipynb) |
| Continuar frases e programas | [Pré-treino](#pretreino) |
| Responder perguntas | [Pares de pergunta e resposta](#qa) |
| Usar contexto de turnos anteriores | [Chat com histórico](#chat) |
| Gerar funções com indentação | [Programação](#codigo) |
| Resolver problemas com verificação | [Raciocínio](#raciocinio) |
| Treinar com dados próprios no terminal | [Receitas de execução](#terminal) |
| Continuar em outra máquina | [Salvar e retomar](#retomar) |

## 1. Primeira execução

Os dois notebooks usam a V5 em **CPU com NumPy**. A opção de GPU do serviço
não acelera esse backend. O [notebook de 100M](../notebook/treino_llm_100m_kaggle.ipynb)
é outro projeto de treino dentro do repositório, com PyTorch e pesos diferentes.
Não misture seus arquivos .pt com os .npz da oficina.

1. Abra o notebook da plataforma. Mantenha `MODO = "demo"` e `PERFIL = "misto"`.
2. Execute todas as células em ordem. O exemplo gera 150 frases e 240 conversas.
   Faz 8 atualizações na base e 8 no ajuste. O objetivo é testar a instalação.
3. Confira as duas etapas em `primeiro-teste/base` e `primeiro-teste/ajuste`.
   Cada uma contém `plan.json`, `tokens/` e `model/`.
4. Para treinar de verdade, troque `NOME`, selecione o modo e informe os arquivos.
   A variável `PERFIL` seleciona exemplos sintéticos e sondas de avaliação.
   **As habilidades aprendidas dependem do conteúdo de INSTRUCOES.** Selecionar
   `codigo` com perguntas de geografia continua treinando geografia.

### Kaggle

[Baixe o notebook](https://raw.githubusercontent.com/faireye-hive/llm_zero/14722b62fa22140b12972826b20b99d6c46c41cc/notebook/v5_kaggle.ipynb)
e importe o arquivo .ipynb em um notebook do Kaggle. Em **Add Input**, anexe o
dataset privado. Copie o caminho real do arquivo no painel de entradas, inclusive
eventuais subpastas. O valor no exemplo é ilustrativo.

- Use `/kaggle/input/...` para leitura e `/kaggle/working/llm_zero_v5` para saídas.
- Ative Internet para o checkout do código ou anexe uma cópia confiável do
  repositório e informe `REPO_LOCAL` na segunda célula de código.
- Confira a pasta em Output antes de encerrar. Ao salvar uma versão que reexecuta
  o notebook, confirme que as entradas existem em uma sessão limpa. Para continuar
  de uma saída anterior, anexe essa saída e use `COPIAR_ANTES = True`.

### Google Colab

Abra o [notebook](../notebook/v5_colab.ipynb) no Colab. Use o painel de arquivos
para enviar o corpus e as instruções. Em uma sessão local, use caminhos como
`/content/pre.txt`. Para persistir a saída, revise o código, defina
`USAR_DRIVE = True` e autorize a montagem. Escolha a pasta do Drive como entrada
se os próprios dados estiverem lá. Sem Drive, os arquivos em `/content` podem
desaparecer com a sessão. Baixe o ZIP antes de sair. Com Drive, gravar muitos
checkpoints pode aumentar a latência.

Os notebooks buscam o código no commit `caf24da2` para que uma atualização da
branch não mude o experimento. Se a rede estiver desativada, use uma pasta local
com esses módulos. Reinicie o kernel ao trocar de revisão. Não copie células
isoladas para uma sessão vazia. As definições vêm das células anteriores.

### Configuração por objetivo

| MODO | Origem dos pesos | Entrada | Resultado |
|---|---|---|---|
| `demo` | Aleatória | Exemplos gerados | Teste de base e ajuste |
| `base` | Aleatória | CORPUS | Modelo de continuação |
| `ajuste` | BASE_EXISTENTE | INSTRUCOES | Modelo que responde a comandos |
| `completo` | Aleatória, depois a base recém-treinada | CORPUS e INSTRUCOES | Duas etapas independentes |
| `retomar` | Último estado da etapa | ETAPA_ANTERIOR e TOTAL_RETOMADA | Mais passos no mesmo treino |
| `avaliar` | Melhor ou último estado | ETAPA_ANTERIOR | Métricas e geração sem mudança de pesos |

**Se você já tem `checkpoints/pretrain-v3-zero`**, copie pelo menos `best.npz`
e `tokenizer_v4.json` juntos para uma pasta acessível. Experimente primeiro o
modo de ajuste. Na célula de configuração, edite os valores antes de executar
as células de preparação. Ajuste também os caminhos, por exemplo no Colab.

```python
MODO = "ajuste"
NOME = "perguntas-01"
PERFIL = "perguntas"
INSTRUCOES = "/content/perguntas.jsonl"
BASE_EXISTENTE = "/content/pretrain-v3-zero/best.npz"
PASSOS_AJUSTE = 500
INTERVALO = 50
CHECKPOINT = "best"
```

A arquitetura e o vocabulário vêm do checkpoint. Mudar CONTEXTO no notebook
só afeta uma base nova. A oficina mede a maior conversa pelo tokenizador
real antes de iniciar. Se a base tiver contexto 64, um exemplo com 91 alvos
é grande demais. Encurte as conversas sem separar pergunta e resposta ou
treine uma base nova com espaço suficiente.

<a id="pretreino"></a>
## 2. Pré-treino com texto e código

O pré-treino usa `loss-mode all`. Cada posição aprende o próximo token.
Em TXT, cada linha não vazia é um documento.

```text
A menina abriu o livro e começou a ler.
Quando a chuva passou, o ônibus saiu da estação.
```

Para vários parágrafos ou código multilinha, use extensão `.jsonl` e guarde
**um objeto JSON por linha física**. Dentro do campo de texto use `\n`.
Mantenha o mesmo `source_id` nos trechos da mesma origem para agrupá-los
na divisão. Use origens diferentes em quantidade suficiente para que
treino e validação tenham documentos.

```jsonl
{"source_id":"livro-01","text":"A menina abriu o livro.\nEra uma história sobre estrelas."}
{"source_id":"modulo-02","text":"def dobro(x):\n    return 2 * x\n"}
```

A oficina usa extensão para selecionar o formato. Divide e deduplica antes
de treinar o tokenizador no treino. Confere sobreposição ao codificar e
isola a atenção entre documentos. Reserve dados de teste antes da divisão.
Ao usar programas, prefira agrupar por projeto. Use arquivos que você pode
utilizar e remova segredos, chaves e informações pessoais.

Para uma base nova, comece com CONTEXTO 192. Para programas mais extensos,
meça os comprimentos e avalie 256 ou 512 se couber em memória. A matriz de
atenção cresce aproximadamente com o quadrado do contexto. Reduza BATCH e
aumente ACUMULAR se faltar memória. O exemplo usa um vocabulário de 2.048
e até duas palavras por expressão para reduzir a dependência de frases inteiras.
Teste prefixos curtos e compare a tokenização com a da frase inteira.

<a id="qa"></a>
## 3. Perguntas e respostas

Com uma base pronta, use `MODO = "ajuste"` e `PERFIL = "perguntas"`. O
carregador da oficina aceita este formato simples em UTF-8.

```jsonl
{"pergunta":"Para que serve free -h no Linux?","resposta":"Mostra informações de memória RAM e swap em unidades legíveis."}
{"pergunta":"Qual é o dobro de 7?","resposta":"14."}
{"pergunta":"O aviso diz que a biblioteca fecha às 18h. Quando ela fecha?","resposta":"Às 18h."}
```

A oficina converte cada par para `messages`. O comando original
`prepare_chat_dataset.py` aceita diretamente o formato `messages` da próxima
seção. Em ambos, o treinamento com `--loss-mode assistant` dá peso às respostas
do assistente e ao EOS que encerra cada resposta. O modelo lê a pergunta para prever a resposta.
Um arquivo de fatos sem perguntas continua sendo material de pré-treino.

Inclua perguntas com formulações variadas, respostas corretas e casos em que
faltam dados. Reserve reformulações por assunto antes de gerar os arquivos.
A divisão automática agrupa a primeira pergunta com normalização Unicode NFC,
caixa e espaços, preservando acentos e o conteúdo gravado. Ela não identifica
paráfrases nem separa temas. Três linhas
são exemplos de formato e podem produzir uma divisão vazia. A demonstração
inclui dezenas de registros para testar o fluxo.

<a id="chat"></a>
## 4. Chat com vários turnos

#### Como o modelo aprende a parar

Para cada resposta, o alvo seguinte passa a ser EOS (258). Em turnos
intermediários, o USER que abre a próxima pergunta permanece na entrada.
A saída nessa posição recebe EOS. Assim o modelo aprende a encerrar cada
resposta e pode ler o histórico exatamente como ele chega em `--dialogue`.
O vocabulário, a quantidade de posições e os pesos da base permanecem compatíveis.

Aplique a mudança preparando **outra pasta** de tokens de chat com o
tokenizador da base. Inicie o ajuste com `--init-from`. Para retomar um
treino anterior com `--resume`, conserve a pasta original. Manifestos antigos
usam EOS apenas no último turno. Para reproduzir a preparação anterior
use `--group-by exact --turn-end final` em `prepare_chat_dataset.py`.
O padrão novo `--turn-end each` requer amostragem `auto` ou `conversation`.
A política integra a identidade dos dados verificada na retomada.

#### Formato de entrada

Cada registro representa uma conversa completa. Use um `system` opcional no
início, alterne `user` e `assistant` e termine com uma resposta não vazia.
Não escreva marcadores especiais dentro do texto.

```jsonl
{"messages":[{"role":"user","content":"Meu gato se chama Nilo."},{"role":"assistant","content":"Entendi."},{"role":"user","content":"Como se chama meu gato?"},{"role":"assistant","content":"Nilo."}]}
{"messages":[{"role":"system","content":"Responda em português, de forma breve."},{"role":"user","content":"Qual é a capital do Paraná?"},{"role":"assistant","content":"Curitiba."}]}
```

Varie nomes, datas, cores e entidades. Inclua correções de informação,
perguntas de acompanhamento e pedidos de esclarecimento. Se usar sempre
um `system`, reproduza esse texto na inferência com `--system` ou
`Dialogue(modelo, tok, system="...")`.

```bash
python3 chat.py --model runs/chat/model --dialogue --max-new-tokens 48
```

O modo `--dialogue` reapresenta os turnos recentes e elimina os pares antigos
inteiros quando necessário. Use `/limpar` para apagar o histórico da sessão e
`sair` para encerrar. `--interactive` permanece disponível para perguntas
independentes. O histórico vive na memória do processo e não atualiza pesos.

Em uma nova célula após o ajuste, teste duas perguntas consecutivas.

```python
sessao = Dialogue(modelo, tok)
print(sessao.ask("Meu gato se chama Pingo.", 32))
print(sessao.ask("Como se chama meu gato?", 32))
```

O retorno contém o texto e quantos pares anteriores chegaram ao modelo.
Se o segundo número for zero, não houve um par anterior disponível que coubesse.
A geração usa uma janela móvel quando a resposta ultrapassa o contexto.

<a id="codigo"></a>
## 5. Programação

Para completar arquivos, comece com documentos de código da seção 2. Para
responder a pedidos, ajuste com instruções e soluções revisadas. Preserve a
indentação e treine um formato consistente. Estes exemplos pedem Python puro.

```jsonl
{"pergunta":"Implemente dobro(x) em Python. Devolva apenas o código.","resposta":"def dobro(x):\n    return x * 2"}
{"pergunta":"Implemente em Python ultimo(itens), retornando None para lista vazia.","resposta":"def ultimo(itens):\n    return itens[-1] if itens else None"}
```

No notebook, `PERFIL = "codigo"` verifica a análise sintática com `ast.parse`.
Um programa pode passar nessa análise e ainda calcular um valor incorreto.
Mantenha casos de teste separados com entradas típicas, vazias, negativas e
limítrofes. Revise o texto antes de qualquer execução. Não execute respostas
do modelo automaticamente no mesmo ambiente que contém o Drive ou segredos.

<a id="raciocinio"></a>
## 6. Raciocínio e respostas verificáveis

O objetivo é resolver tarefas novas e produzir uma explicação curta que
outra pessoa possa conferir. Uma resposta fluente não permite inferir como o
modelo chegou internamente à conclusão. Use exemplos com premissas, uma
justificativa útil e uma linha final padronizada.

```jsonl
{"pergunta":"Em 3 caixas há 4 livros em cada uma. Quantos livros há ao todo?","resposta":"São 3 grupos de 4 livros. 3 × 4 = 12.\nResposta: 12"}
{"pergunta":"Todo quadrado tem quatro lados. A figura é um quadrado. Quantos lados ela tem?","resposta":"A figura satisfaz a regra dos quadrados.\nResposta: 4"}
{"pergunta":"Um trem saiu de manhã. A que horas chegou?","resposta":"Falta o horário de chegada ou a duração e o horário exato de saída.\nResposta: dados insuficientes"}
```

Crie conjuntos de teste com números e formulações inéditas. Faça pares que
alterem um dado relevante e exijam respostas diferentes. Calcule os gabaritos
separadamente. O exemplo a seguir avalia a resposta final de 20 problemas e
pode ser usado após a célula de avaliação de um modelo ajustado. Reserve esses
problemas fora do treino. Faça revisão separada das justificativas.

```python
resultados = []
for n in range(91, 111):
    pergunta = f"Há {n} livros. Chegam mais 9. Quantos há agora?"
    teste = lab.grade(modelo, tok, pergunta, str(n + 9), "raciocinio", budget=80)
    resultados.append(teste["correct_final"])
print(f"Acertos finais: {sum(resultados)}/{len(resultados)}")
```

O avaliador espera uma linha final `Resposta: 100` com o valor exato. Se a
resposta for `100 livros.`, a comparação com `100` falha. Para medir o efeito
da explicação, treine uma segunda cópia da mesma base com somente a linha final
e compare ambas no mesmo teste. O [benchmark de paridade](TRAINER_NUMPY_V5.md)
é um teste independente de generalização em sequências binárias.

<a id="terminal"></a>
## 7. Receitas de execução no terminal

Execute a partir da raiz do projeto com Python 3.10 ou superior. Use uma
pasta nova por experiência. Os caminhos abaixo estão em `runs/`, ignorada
pelo Git. A oficina não precisa do PyTorch.

```bash
python3 -m pip install -r requirements-numpy.txt
python3 - <<'PY'
from educational_numpy import lab, lab_examples

# Troque misto por perguntas, chat, codigo ou raciocinio.
texto, instrucoes = lab_examples.demo("runs/amostras", "misto")
lab.base_data(texto, "runs/base", vocab=384, dim=16, heads=2,
              hidden=32, layers=1, repeats=2, context=192)
lab.fit("runs/base", 8, interval=4, batch=2)
lab.sft_data(instrucoes, "runs/chat", "runs/base/model/last.npz")
lab.fit("runs/chat", 8, interval=4, batch=2)
lab.evaluate("runs/chat", checkpoint="last", examples=2)
PY
```

<a id="comparacao"></a>
### Comparar o pré-treino com o ajuste

Depois da demonstração acima, rode na raiz do repositório.

```bash
python3 -m educational_numpy.compare \
    runs/base/model/last.npz runs/chat/model/last.npz \
    --text-data runs/base/tokens --chat-data runs/chat/tokens \
    --cases examples/habilidades.jsonl --batches 0 --seed 42
```

O primeiro modelo é a referência. Informe arquivos explícitos quando quiser
comparar `best.npz` e `last.npz`. Todos precisam compartilhar o contexto e o
tokenizador. As três fontes de avaliação são opcionais, com pelo menos uma
obrigatória. O relatório JSON inclui identificadores dos dados e métricas
agregadas, sem salvar perguntas ou respostas geradas.

| Campo | Como interpretar |
|---|---|
| `text` | Texto com atenção isolada por documento. O protocolo `once` evita contar duas vezes o mesmo alvo. |
| `chat` | Métricas de tokens das respostas e de encerramento. |
| `delta_val_loss` | Loss de validação menos a da referência. Se cair em chat e subir em texto, investigue perda de desempenho após o ajuste. |
| `loss_gap` | Loss de validação menos a de treino, ambas sem dropout. Uma diferença crescente pode indicar sobreajuste. |
| `skills` | Contagens por tarefa. Divida cada acerto por `cases` para obter a fração. |

`--batches 0` percorre treino e validação inteiros. Em corpus grande,
comece com `--batches 32`. A amostra é a mesma para cada modelo. Para
avaliar só texto ou só chat, omita a outra fonte e `--cases`.

Os [oito casos](../examples/habilidades.jsonl) servem para testar o fluxo.
Crie uma cópia com questões inéditas para seu domínio. Quando há dados de chat,
o comparador rejeita casos cuja pergunta inicial normalizada já aparece no
treino ou na validação de chat. Reserve também paráfrases e confira o pré-treino
separadamente. Em vários turnos, o modelo usa as próprias respostas anteriores.
`full_history` conta casos que conservaram o histórico inteiro. `exact` compara
a resposta final após retirar espaços externos. Em raciocínio, `correct_final`
lê a última linha no formato `Resposta: 16`. Em código, `syntax_ok` indica
sintaxe Python aceita pelo analisador. O avaliador não executa código gerado.
Resultados em poucos exemplos não estimam capacidade geral.

### Treino com seus dados

```bash
python3 - <<'PY'
from educational_numpy import lab
lab.base_data("dataset/pre.txt", "runs/pt", context=192, repeats=2)
lab.fit("runs/pt", 5000, interval=100, batch=4, accumulation=2, warmup_context=1000)
lab.evaluate("runs/pt")
PY
```

Avalie a base antes de escolher o arquivo para ajuste. Se você já tem uma
base, pode pular o comando anterior e apontar diretamente para o checkpoint.

```bash
python3 - <<'PY'
from educational_numpy import lab
lab.sft_data("dataset/conversas.jsonl", "runs/assistente", "runs/pt/model/best.npz")
lab.fit("runs/assistente", 500, lr=.0005, interval=50, batch=2)
lab.evaluate("runs/assistente", examples=3)
PY
python3 chat.py --model runs/assistente/model --chat "Para que serve free -h no Linux?"
python3 chat.py --model runs/assistente/model --dialogue
```

Para **um modelo por habilidade**, repita o ajuste com a mesma base, outro
arquivo e outro diretório de saída. Para **um modelo misto**, reúna os
registros dos quatro tipos no mesmo JSONL, confira a distribuição e meça o
desempenho de cada categoria separadamente. Uma resposta longa fornece mais
alvos de treino do que uma curta. Use dados de revisão para investigar
esquecimento em ajustes sucessivos. O [guia de continuação](PRETREINO_CONTINUACAO.md)
documenta a experiência separada de replay.

<a id="retomar"></a>
## 8. Salvar, retomar e avaliar

| Arquivo da etapa | Utilidade |
|---|---|
| `plan.json` | Identifica a fase e a configuração de preparação |
| `tokens/` | Dados binários, manifesto e vocabulário para retomar |
| `model/last.npz` | Passo mais recente com pesos, otimizador e scheduler |
| `model/best.npz` | Menor loss nas validações agendadas, possivelmente o passo zero |
| `model/tokenizer_v4.json` | Vocabulário exato esperado pelo modelo |
| `model/metrics.jsonl` | Treino, validação e diagnóstico |

- Para transferir uma etapa, habilite `GERAR_ZIP` e execute a célula de
  exportação. Guarde a pasta inteira em local privado. Tokens são reversíveis.
  O ZIP também pode expor caminhos e prompts. Para inferência basta manter o
  .npz e seu tokenizer juntos. Um .npz de treino inclui o otimizador.
- Descompacte o ZIP. Aponte `ETAPA_ANTERIOR` para a pasta que contém
  `plan.json`, não para o arquivo .npz. Use um NOME novo ao copiar a etapa.
  Retomar um ajuste interrompido requer a etapa de ajuste, sem depender do
  caminho antigo do modelo base. Para refazer a preparação, use os originais.
- Para retomar após 500 passos e chegar a 800, use `TOTAL_RETOMADA = 800`.
  O horizonte do scheduler permanece o anterior. Para alterar os dados ou a
  taxa de aprendizado, faça um novo ajuste em uma pasta nova.
- Se a sessão foi interrompida antes da criação de `last.npz`, faça uma nova
  preparação com outro nome. O ZIP só existe após a exportação. Para sessões
  longas, confira periodicamente se o último checkpoint está persistido.
- Modelos treinados com a CLI antiga, sem `plan.json`, podem ser usados em
  `ajuste`. Para retomar o treino original, use a CLI da versão que os salvou.

```bash
python3 - <<'PY'
from educational_numpy import lab
lab.fit("runs/assistente", 800, resume=True, interval=50)
lab.evaluate("runs/assistente", checkpoint="last", examples=2)
PY
```

### Como decidir se valeu a pena

Compare o mesmo conjunto independente antes e depois. Na base, observe
`all_loss`, perplexidade e bits por byte. No ajuste, use `assistant_loss`,
`assistant_accuracy` e geração livre. Acurácia por token com respostas reais
no contexto não equivale à proporção de perguntas resolvidas. Em chat,
varie o fato do primeiro turno e meça se a resposta acompanha a mudança.
Em código separe sintaxe e correção funcional. Em raciocínio conte respostas
finais e examine a validade das explicações.

### Problemas comuns

| Sintoma | Ação |
|---|---|
| Variável ausente ou módulo antigo | Reinicie a sessão e execute as células em ordem, começando pelo armazenamento. |
| Split vazio | Use mais perguntas iniciais distintas ou mais fontes independentes. Não copie exemplos para os dois lados. |
| Conversa longa | Consulte a maior conversa medida e ajuste os dados ou a base. A oficina não descarta turnos silenciosamente. |
| Melhor passo igual a zero | Compare last e best, reduza o intervalo de avaliação e revise o corpus e a taxa de aprendizado. |
| Resposta repetitiva | Verifique o modelo escolhido, o formato dos dados e as gerações sobre perguntas não vistas antes de aumentar passos. |
| Diretório existente | Escolha retomar, avaliar ou um nome de experimento novo. |
| Sessão sem rede | Anexe o repositório e preencha REPO_LOCAL. |
| Memória esgotada | Reduza batch, contexto, camadas ou repetições. Contextos longos tornam a atenção mais cara. |

### Verificação do código

```bash
python3 -m unittest discover -s tests -p 'test_lab.py' -v
python3 -m unittest discover -s tests -p 'test_notebooks_v5.py' -v
```

Os testes locais usam CPU e substituem os caminhos do serviço e o download do
repositório. Montagem do Drive, rede dos serviços e persistência real exigem
uma sessão na plataforma escolhida.
