# Teste A/B: separar documentos no pré-treino

O modo `--packed-document-isolation` impede que a atenção use o documento
anterior e não pontua a transição artificial de EOS para BOS. O EOS que
encerra cada texto continua sendo aprendido. Um documento JSONL com mais de
uma frase continua sendo um documento; suas frases internas não são separadas.

O modo é opcional. Checkpoints antigos continuam carregáveis e não mudam de
objetivo automaticamente ao usar `--resume`. Para experimentar um objetivo
diferente com pesos existentes, use `--init-from` em **duas pastas novas**.
Isso reinicia o AdamW, o agendador e a contagem de passos igualmente nos
dois lados. Use o mesmo arquivo NPZ como ponto de partida e deixe o
`tokenizer_v4.json` correspondente na pasta dele.

## Comparar sem refazer o tokenizer ou os dados

Da raiz do repositório, ajuste `base` para o checkpoint arquivado de 5.000
passos e `dados` para o diretório de tokens já preparado:

```bash
base=checkpoints/continuacao-controle/base-5000.npz
dados=tokens/pretrain-completion-v1
test -f "$base" && test -f "$dados/manifest.json"
```

Só prossiga se ambos os caminhos existirem. Abaixo, o tratamento e o
controle fazem 1.000 novos updates. Ajuste o orçamento igualmente para ambos,
se necessário. Não use pastas que já contenham checkpoints.

```bash
python -m educational_numpy.train_v4 --data "$dados" --init-from "$base" \
  --output checkpoints/ab-packed-controle --steps 1000 --seed 42 --mdl-mode none --eval-every 250 \
  --no-packed-document-isolation

python -m educational_numpy.train_v4 --data "$dados" --init-from "$base" \
  --output checkpoints/ab-packed-isolado --steps 1000 --seed 42 --mdl-mode none --eval-every 250 \
  --packed-document-isolation

mkdir -p reports
python benchmark_completion.py --eval-data "$dados" \
  --model checkpoints/ab-packed-controle/last.npz \
  --model checkpoints/ab-packed-isolado/last.npz \
  --output reports/ab-isolamento.json
```

Compare se as primeiras uma ou duas palavras são gramaticais e pertinentes,
e depois se o restante continua coerente. Consulte `reports/ab-isolamento.key.json`
só depois de julgar as saídas. Não use o loss nativo de cada braço como
critério direto: um braço pontua transições estruturais que o outro não pontua.
Não compare os melhores passos de cada braço pelo loss; `last.npz` fixa o
mesmo orçamento. Checkpoints, textos de treino e relatórios não devem ser
versionados.

Estender `--steps` com `--resume` continua o treino, mas não estende a curva
original da taxa de aprendizado. Depois do horizonte salvo, o agendador
cosseno permanece na taxa mínima.
