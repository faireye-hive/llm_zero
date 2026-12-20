# Resultados de validação da V1

Ambiente: Python 3.12.16, NumPy 2.3.5, PyTorch 2.6.0+cpu.
Não havia GPU CUDA disponível.

| Teste | Resultado |
|---|---|
| unittest discover -s tests -v | 9 testes passaram |
| Tokenizador V4 selftest | Passou |
| Smoke CPU completo | Passou |
| Retomar 2 -> 4 passos versus 4 contínuos | Pesos bit a bit idênticos em CPU |
| NumPy: derivadas analíticas vs diferenças finitas | Passou |
| NumPy vs PyTorch: logits, loss e todos os gradientes | Passou (tolerâncias numéricas) |
| NumPy: treino, exportação NPZ e inferência recarregada | Passou |
| Modelo padrão 8.917.248 parâmetros, forward/backward/AdamW | Passou |
| DDP com 2 processos | Não validado: ambiente bloqueou rede/socket Gloo antes do treinamento |
| GPUs CUDA, FP16/BF16 no Kaggle | Não executado |

Teste do modelo padrão: batch 1, contexto efetivo 64, vocabulário 8192,
entrada/alvos sintéticos fixos; após uma atualização AdamW, loss de
9,121407 para 8,517705 nesse mesmo lote. Demonstra que o gradiente e a
atualização funcionam, não generalização.

No experimento didático de 20 passos (dim 16, uma camada, duas heads,
FFN 32, contexto 16, batch 2, vocabulário 442), loss por minibatch de
6,0741 no primeiro passo para 5,3414 no passo 20. Como minibatches variam,
isso é apenas um sinal técnico; testes de overfit usam o mesmo lote fixo.

O teste de ponta a ponta usou corpus sintético de 216 linhas e um modelo
pequeno, 4 passos, com validação e checkpoint. Não foi um pré-treinamento
de linguagem real.

## Reproduzir
```bash
python -m unittest discover -s tests -v
python scripts/smoke_test.py
# Em ambiente com suporte a processos e sockets locais:
python scripts/smoke_test.py --ddp
```
