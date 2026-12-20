# Meta — LLM Modular do Zero (V1)

## Resultado pretendido
Construir uma LLM causal em português brasileiro, treinável do zero,
com arquitetura separada em módulos e tokenizador próprio V4. A versão
didática deve permitir entender as derivadas sem um framework neural.

## Critérios de entrega da fundação
- [x] Tokenizador V4 preservado, com bytes, caracteres, subpalavras, palavras e expressões.
- [x] Embedding, RoPE, atenção causal, RMSNorm, SwiGLU, blocos e LM Head separados.
- [x] Preparação de corpus com split determinístico e tokens binários.
- [x] Trainer com perda de próximo token, AdamW, validação, logs, last/best e resume.
- [x] Inferência local e benchmark de loss/perplexidade.
- [x] Backend principal PyTorch e backend didático independente NumPy.
- [x] Testes de reconstrução, causalidade, gradientes, comparação matemática e aprendizagem.
- [x] Teste de fluxo CPU com treino, retomada, avaliação e inferência.
- [x] README com comandos de cada etapa.

## Próxima meta experimental (não é resultado já alcançado)
- [ ] Selecionar corpus licenciado em PT-BR, separar treino/validação e treinar vocabulário real.
- [ ] Comparar eficiência e cobertura do V4 com alternativas no mesmo corpus inédito.
- [ ] Executar teste curto em uma GPU e então duas GPUs no Kaggle.
- [ ] Pré-treinar o modelo de ~8,9M com 8.192 tokens reais, registrar loss e amostras.
- [ ] Avaliar generalização e, se houver base de linguagem suficiente, preparar SFT de instruções.
- [ ] Comparar arquiteturas multi-token/latentes com a referência causal, sob orçamento semelhante.

O código da base foi implementado; os pesos reais e a qualidade linguística
dependem do dataset e do treinamento futuro. O backend NumPy é voltado a
estudo e modelos pequenos em CPU, não a substituir a eficiência CUDA do PyTorch.
