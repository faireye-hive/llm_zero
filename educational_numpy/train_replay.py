"""Experimento NumPy: ajuste supervisionado com revisão de texto (replay).

Conserva o contexto inteiro e distribui a loss por um orçamento exato de alvos.
Não altera o trainer V4 normal; não usa MDL.
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from .checkpoint_v2 import load_model, restore_optimizer, save
from .data_v2 import DataV2, BOS, PAD
from .optimizer import AdamW
from .scheduler import LRSchedule
from .training_v3 import accumulate_gradients, evaluate_v3


def prepare(raw, chat, seed, step, targets, chat_targets):
    """Mesmo conjunto candidato por passo; máscara aninhada por tratamento."""
    rr, rc, ps = [np.random.default_rng(np.random.SeedSequence([seed, step, i]))
                  for i in range(3)]
    rows, nc, nr = [], 0, 0
    # Mantenha tamanhos candidatos iguais entre 50%, 80% e 100%.
    while nc < targets:
        x, y, valid, assistant = chat.sample("train", 4 if not rows else 1, rc)
        for i in range(len(x)):
            ok = valid[i] & assistant[i]
            rows.append((x[i], y[i], ok, 0))
            nc += int(ok.sum())
    while nr < (targets + 1) // 2:
        x, y, valid, _ = raw.sample("train", 1, rr)
        rows.append((x[0], y[0], valid[0], 1))
        nr += int(valid[0].sum())
    width = max(len(row[0]) for row in rows)
    x = np.full((len(rows), width), PAD, np.int64)
    y = x.copy()
    good = [np.zeros_like(x, dtype=bool) for _ in range(2)]
    for i, (a, b, ok, domain) in enumerate(rows):
        x[i, :len(a)], y[i, :len(b)] = a, b
        good[domain][i, :len(b)] = ok
    ranked = [ps.permutation(np.flatnonzero(g)) for g in good]
    keep = np.zeros_like(x, dtype=bool)
    keep.flat[ranked[0][:chat_targets]] = True
    keep.flat[ranked[1][:targets-chat_targets]] = True
    if int(keep.sum()) != targets or np.any(keep & ((y == BOS) | (y == PAD))):
        raise ValueError("Máscara de supervisão inválida")
    return x, y, keep, np.zeros_like(keep)


def run(a):
    if min(a.steps, a.targets_per_step, a.save_every, a.eval_every) < 1:
        raise ValueError("Passos, alvos e intervalos devem ser positivos")
    if not 50 <= a.chat_percent <= 100:
        raise ValueError("Use uma proporção de conversas entre 50 e 100")
    product = a.targets_per_step * a.chat_percent
    if product % 100:
        raise ValueError("Escolha alvos por passo que permitam a proporção exata")
    chat_targets = product // 100
    out = Path(a.output)
    model, tok, meta, source = load_model(out / "last.npz" if a.resume else a.init_from)
    raw = DataV2(a.raw, model.cfg.context, packed_eval="once", packed_document_isolation=True)
    chat = DataV2(a.chat, model.cfg.context, sampling="conversation",
                  long_conversations=a.long_conversations)
    if not raw.identity["tokenizer_sha256"] == chat.identity["tokenizer_sha256"] == meta["data"]["tokenizer_sha256"]:
        raise ValueError("Pré-treino, conversas e checkpoint exigem o mesmo tokenizer")
    config = dict(raw=raw.identity, chat=chat.identity, seed=a.seed,
                  targets_per_step=a.targets_per_step, chat_percent=a.chat_percent,
                  lr=a.lr, min_lr=a.min_lr, warmup_steps=a.warmup_steps,
                  long_conversations=a.long_conversations)
    opt = AdamW(model.parameters(), lr=a.lr, weight_decay=.01)
    if a.resume:
        if meta.get("replay_config") != config:
            raise ValueError("Retomada exige os mesmos dados e parâmetros de replay")
        horizon = int(meta["schedule"]["config"]["total_steps"])
        if a.schedule_steps is not None and horizon != a.schedule_steps:
            raise ValueError("Não altere o horizonte ao retomar")
        schedule = LRSchedule.from_state(meta["schedule"])
        restore_optimizer(source, model, opt, meta)
        start = opt.t
        if a.steps < start:
            raise ValueError("O objetivo de passos é menor que o checkpoint")
    else:
        if out.exists():
            raise FileExistsError(f"Use uma pasta de saída nova: {out}")
        horizon = a.schedule_steps or a.steps
        schedule = LRSchedule(a.lr, a.min_lr, a.warmup_steps, horizon, "cosine")
        out.mkdir(parents=True)
        shutil.copyfile(source.parent / "tokenizer_v4.json", out / "tokenizer_v4.json")
        start = 0

    def report(step):
        rv = evaluate_v3(model, raw, 8, a.eval_batches, a.seed)
        cv = evaluate_v3(model, chat, 8, a.eval_batches, a.seed)
        result = dict(event="validation", step=step, raw=rv, chat=cv,
                      chat_targets=step*chat_targets,
                      raw_targets=step*(a.targets_per_step-chat_targets))
        line = json.dumps(result, allow_nan=False)
        print(line, flush=True)
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(line+"\n")

    def checkpoint(step):
        metadata = dict(version=4, config=model.cfg.to_dict(), step=step,
                        data={"tokenizer_sha256":raw.identity["tokenizer_sha256"]},
                        replay_config=config, schedule=schedule.state_dict(step))
        save(out / "last.npz", model, opt, metadata)
        save(out / f"step-{step:06d}.npz", model, opt, metadata)

    print(json.dumps(dict(event="config", parameters=model.cfg.parameter_count(),
                          context=model.cfg.context, skipped=chat.skipped,
                          chat_targets_per_step=chat_targets,
                          raw_targets_per_step=a.targets_per_step-chat_targets)), flush=True)
    if start == 0:
        report(0)
    for step in range(start+1, a.steps+1):
        batch = prepare(raw, chat, a.seed, step, a.targets_per_step, chat_targets)
        loss, mass = accumulate_gradients(model, [batch], "all", 0.,
                                          packed_document_isolation=True)
        if mass != a.targets_per_step:
            raise ValueError("Orçamento de alvos divergente")
        opt.lr = schedule.lr_at(step)
        opt.step(clip=1.)
        if step % a.save_every == 0 or step == a.steps:
            checkpoint(step)
        if step % a.eval_every == 0 or step == a.steps:
            print(json.dumps(dict(event="train", step=step, loss=loss, lr=opt.lr)), flush=True)
            report(step)
    print(f"Treino salvo: {out / 'last.npz'}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", required=True, help="tokens de texto")
    p.add_argument("--chat", required=True, help="tokens de conversas")
    p.add_argument("--output", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--init-from", help="checkpoint para iniciar outra fase")
    group.add_argument("--resume", action="store_true", help="retoma last.npz do replay")
    p.add_argument("--steps", type=int, default=500)
    p.add_argument("--schedule-steps", type=int)
    p.add_argument("--targets-per-step", type=int, default=100)
    p.add_argument("--chat-percent", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--lr", type=float, default=.0005)
    p.add_argument("--min-lr", type=float, default=.00005)
    p.add_argument("--warmup-steps", type=int, default=50)
    p.add_argument("--long-conversations", choices=("error", "skip"), default="error")
    p.add_argument("--eval-batches", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=50)
    run(p.parse_args())


if __name__ == "__main__":
    main()
