"""Pré-treinamento causal e SFT de chat do zero, com CPU/CUDA, DDP e retomada."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import shutil
import time
import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from config import ModelConfig
from model import ModularLLM
from model.llm import BOS_ID, USER_ID, ASSISTANT_ID
from data import TokenDataset
from checkpoint import save_atomic, load_checkpoint
from prepare_dataset import sha256
from runtime import setup, precision_mode, autocast


def lr_for_step(step, lr, warmup, decay, min_lr_ratio):
    if warmup and step <= warmup:
        return lr * step / warmup
    if decay:
        f = min(1, max(0, (step - warmup) / max(1, decay - warmup)))
        return lr * (min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (1 + math.cos(math.pi * f)))
    return lr


@torch.inference_mode()
def evaluate(model, data, context, batch_size, batches, device, precision, seed=12345):
    """Função mantida para compatibilidade com benchmark.py e scripts legados."""
    was_training = model.training
    model.eval()
    g = torch.Generator().manual_seed(seed)
    losses = []
    try:
        for _ in range(batches):
            x, y = data.batch("val", batch_size, context, g, device)
            with autocast(device, precision):
                _, loss = model(x, y, packed_document_isolation=getattr(data, "packed_document_isolation", False))
            losses.append(loss.item())
    finally:
        model.train(was_training)
    return sum(losses) / len(losses)


@torch.inference_mode()
def evaluate_detailed(model, data, context, batch_size, max_batches, device, precision,
                      seed=12345, packed_eval="once"):
    """Validação sem dupla contagem (packed_eval='once') com BPB, acurácia e perplexidade."""
    was_training = model.training
    model.eval()
    byte_lengths = torch.from_numpy(data.token_byte_lengths()).to(device)
    stats = {name: {"nll": 0.0, "count": 0, "correct": 0, "bytes": 0, "text_nll": 0.0}
             for name in ("all", "assistant")}
    iso = getattr(data, "packed_document_isolation", False)
    try:
        for x, y, valid, assistant in data.validation_batches(
                context, batch_size, max_batches, seed, packed_eval=packed_eval, device=device):
            with autocast(device, precision):
                logits, _ = model(x, packed_document_isolation=iso)
            flat_logits = logits.float().reshape(-1, logits.shape[-1])
            flat_y = y.reshape(-1)
            nll = F.cross_entropy(flat_logits, flat_y, ignore_index=-100, reduction="none").reshape(y.shape)
            hits = logits.argmax(dim=-1) == y
            safe_y = torch.where(valid, y, torch.zeros_like(y))
            sizes = byte_lengths[safe_y]
            for name, mask in (("all", valid), ("assistant", valid & assistant)):
                s = stats[name]
                cnt = int(mask.sum().item())
                if not cnt:
                    continue
                s["nll"] += float(nll[mask].double().sum().item())
                s["count"] += cnt
                s["correct"] += int(hits[mask].sum().item())
                s["bytes"] += int(sizes[mask].sum().item())
                s["text_nll"] += float(nll[mask & (sizes > 0)].double().sum().item())
    finally:
        model.train(was_training)
    out = {}
    for name, s in stats.items():
        n, b = s["count"], s["bytes"]
        out[f"{name}_tokens"] = n
        out[f"{name}_bytes"] = b
        if n:
            loss = s["nll"] / n
            if not math.isfinite(loss):
                raise FloatingPointError("Validação não finita")
            out[f"{name}_loss"] = loss
            out[f"{name}_accuracy"] = s["correct"] / n
            out[f"{name}_perplexity"] = math.exp(min(loss, 80))
        if b:
            out[f"{name}_bits_per_byte"] = s["nll"] / (math.log(2) * b)
            out[f"{name}_text_bits_per_byte"] = s["text_nll"] / (math.log(2) * b)
    return out


@torch.inference_mode()
def generate_samples(model, data, prompts, max_new, device, precision):
    tok = data.load_tokenizer()
    was_training = model.training
    model.eval()
    results = []
    try:
        for prompt in prompts:
            ids = tok.encode(prompt, bos=True)
            if data.sampling == "conversation":
                ids = [BOS_ID, USER_ID] + ids[1:] + [ASSISTANT_ID]
            if len(ids) > model.cfg.context:
                results.append({"prompt": prompt, "error": "prompt maior que o contexto"})
                continue
            x = torch.tensor([ids], dtype=torch.long, device=device)
            with autocast(device, precision):
                y = model.generate(x, max_new_tokens=max_new, temperature=0.0, use_cache=True)
            results.append({"prompt": prompt, "generated": tok.decode(y[0, len(ids):].tolist(), errors="replace")})
    finally:
        model.train(was_training)
    return results


def finish_optimizer_step(optimizer, scaler, parameters, clip_grad, mean, world, step):
    """Retorna a norma do gradiente e, em overflow AMP recuperável, a nova escala."""
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
    flags = torch.stack((torch.isfinite(mean), torch.isfinite(grad))).to(torch.int32)
    if world > 1:
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    finite_loss, finite_grad = flags.tolist()
    if not finite_loss or (not finite_grad and not scaler.is_enabled()):
        raise FloatingPointError(f"Loss/grad não finito no passo {step}. Último checkpoint preservado; tente FP32/LR menor.")
    if not finite_grad:
        state = scaler.state_dict()
        new_scale = state["scale"] * state["backoff_factor"]
        if not math.isfinite(new_scale) or new_scale < torch.finfo(torch.float32).tiny:
            raise FloatingPointError(f"Escala FP16 esgotada no passo {step}. Use FP32 ou reduza o LR.")
        scaler.update(new_scale=new_scale)
        state["scale"] = new_scale
        state["_growth_tracker"] = 0
        scaler.load_state_dict(state)
        return grad, new_scale
    scaler.step(optimizer)
    scaler.update()
    return grad, None


def log_record(path, record):
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, allow_nan=False) + "\n")
    print(json.dumps(record, ensure_ascii=False, allow_nan=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--steps", type=int, default=10000, help="Total acumulado de passos")
    p.add_argument("--dim", type=int, default=256)
    p.add_argument("--layers", type=int, default=8)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--hidden-dim", type=int, default=768)
    p.add_argument("--context", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=8, help="Por GPU/processo")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.0, help="Dropout residual e de atenção (0..1)")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min-lr-ratio", type=float, default=.1)
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--decay-steps", type=int, default=0, help="0: LR constante após warmup")
    p.add_argument("--weight-decay", type=float, default=.1)
    p.add_argument("--clip-grad", type=float, default=1.)
    p.add_argument("--sampling", choices=["auto", "conversation", "packed"], default="auto")
    p.add_argument("--loss-mode", choices=["all", "assistant", "weighted"], default="all")
    p.add_argument("--user-weight", type=float, default=0.3)
    p.add_argument("--long-conversations", choices=["error", "skip"], default="error")
    p.add_argument("--packed-eos-weight", type=float, default=1.0,
                   help="Peso do token EOS no pré-treino packed (0 < peso <= 1)")
    p.add_argument("--packed-document-isolation", action=argparse.BooleanOptionalAction, default=False,
                   help="Isola atenção/RoPE por documento e mascara EOS->BOS na loss")
    p.add_argument("--packed-eval", choices=["once", "windows"], default="once",
                   help="once evita repetir alvos na validação; windows reproduz protocolo antigo")
    p.add_argument("--eval-every", type=int, default=200)
    p.add_argument("--eval-batches", type=int, default=8, help="0 avalia todo o split de validação")
    p.add_argument("--patience", type=int, default=0, help="Early stopping após N avaliações sem melhora (0 desativa)")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--keep-every", type=int, default=0, help="Arquiva step-XXXXXXXX.pt; 0 desativa")
    p.add_argument("--generate-every", type=int, default=0, help="Gera amostras periódicas; 0 desativa")
    p.add_argument("--sample-max-new-tokens", type=int, default=40)
    p.add_argument("--sample-prompt", action="append", default=None)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    p.add_argument("--precision", choices=["auto", "fp32", "bf16", "fp16"], default="auto")
    p.add_argument("--threads", type=int, default=0, help="0: padrão PyTorch (no Ryzen 5 4600G, use --threads 6)")
    p.add_argument("--compile", action="store_true", help="Ativa torch.compile quando disponível")
    g = p.add_mutually_exclusive_group()
    g.add_argument("--resume", action="store_true", help="Retoma OUT/last.pt sem recomeçar")
    g.add_argument("--init-from", default=None, help="Importa pesos compatíveis com novo otimizador/scheduler")
    a = p.parse_args()

    if min(a.steps, a.batch_size, a.grad_accum, a.eval_every, a.save_every, a.log_every) <= 0:
        p.error("steps, batches, acumulação e intervalos devem ser > 0")
    if min(a.eval_batches, a.patience, a.keep_every, a.generate_every, a.sample_max_new_tokens) < 0:
        p.error("eval-batches, patience, keep-every, generate-every e sample-max-new-tokens devem ser >= 0")
    if (a.lr <= 0 or a.weight_decay < 0 or a.clip_grad <= 0 or a.warmup < 0 or
        a.decay_steps < 0 or a.threads < 0 or not 0 <= a.min_lr_ratio <= 1 or
        not 0 <= a.dropout < 1 or not 0 <= a.user_weight <= 1 or
        not 0.0 < a.packed_eos_weight <= 1.0 or
        (a.decay_steps and a.decay_steps <= a.warmup)):
        p.error("Hiperparâmetros inválidos")

    device, rank, world = setup(a.device)
    chief = rank == 0
    if a.threads:
        torch.set_num_threads(a.threads)
    elif device.type == "cpu" and chief:
        logical = os.cpu_count() or 1
        rec = max(1, logical // 2) if logical >= 8 else logical
        print(f"Dica CPU: detectadas {logical} threads lógicas; em CPUs SMT (ex.: Ryzen 5 4600G), "
              f"--threads {rec} costuma render mais em matmuls.", flush=True)

    try:
        data = TokenDataset(
            a.data,
            context=a.context,
            sampling=a.sampling,
            long_conversations=a.long_conversations,
            packed_document_isolation=a.packed_document_isolation,
        )
        if data.sampling != "conversation" and a.loss_mode != "all":
            raise ValueError("loss-mode assistant/weighted exigem conversas isoladas (prepare_chat_dataset.py)")
        if a.packed_eos_weight != 1.0 and data.sampling != "packed":
            raise ValueError("--packed-eos-weight é exclusivo do pré-treino packed")

        cfg = ModelConfig(data.vocab_size, a.dim, a.layers, a.heads, a.hidden_dim, a.context)
        if data.sampling == "packed":
            for name in ("train", "val"):
                if len(data.arrays[name]) <= cfg.context:
                    raise ValueError(f"{name} não comporta context={cfg.context}; mais dados ou contexto menor")

        precision = precision_mode(a.precision, device)
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        default_prompts = (["Quem é você?", "Como aprender Python?"]
                           if data.sampling == "conversation" else
                           ["O dia está", "A criança brinca"])
        sample_prompts = a.sample_prompt if a.sample_prompt else default_prompts

        settings = {
            k: getattr(a, k) for k in (
                "batch_size", "grad_accum", "dropout", "lr", "min_lr_ratio",
                "warmup", "decay_steps", "weight_decay", "clip_grad", "seed",
                "eval_batches", "loss_mode", "user_weight", "packed_eos_weight",
                "packed_document_isolation", "packed_eval", "patience",
            )
        }
        settings.update({"precision": precision, "world_size": world, "sampling": data.sampling})
        identity = {k: data.manifest[k] for k in ("vocab_size", "tokenizer_sha256")}
        if data.turn_end == "each":
            identity["turn_end"] = data.turn_end
        identity.update({k: data.manifest[k]["sha256"] for k in ("train", "val")})

        torch.manual_seed(a.seed)
        raw = ModularLLM(cfg, dropout=a.dropout).to(device)
        if a.init_from:
            init_ckpt = load_checkpoint(a.init_from, "cpu")
            if init_ckpt["config"] != cfg.to_dict():
                raise ValueError("--init-from incompatível: arquitetura diferente")
            if init_ckpt["data"]["tokenizer_sha256"] != identity["tokenizer_sha256"]:
                raise ValueError("--init-from incompatível: tokenizador diferente")
            raw.load_state_dict(init_ckpt["model"], strict=True)

        decay = [q for q in raw.parameters() if q.ndim >= 2]
        no_decay = [q for q in raw.parameters() if q.ndim < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": a.weight_decay},
             {"params": no_decay, "weight_decay": 0.0}],
            lr=a.lr, betas=(.9, .95), eps=1e-8)
        scaler = torch.amp.GradScaler("cuda", enabled=precision == "fp16")
        start, best, stale = 0, float("inf"), 0
        metric_name = "assistant_loss" if data.sampling == "conversation" else "all_loss"

        if a.resume:
            c = load_checkpoint(out / "last.pt", "cpu")
            if c["config"] != cfg.to_dict() or c["data"] != identity:
                raise ValueError("Resume incompatível: arquitetura ou dataset mudou")
            if c["settings"] != settings:
                raise ValueError("Resume incompatível: configuração, precisão, sampling ou world_size mudou")
            if sha256(out / "tokenizer_v4.json") != identity["tokenizer_sha256"]:
                raise ValueError("Tokenizador do checkpoint alterado")
            raw.load_state_dict(c["model"])
            optimizer.load_state_dict(c["optimizer"])
            scaler.load_state_dict(c["scaler"])
            start, best = c["step"], c["best_val"]
            stale = int(c.get("stale", 0))
            if start >= a.steps:
                raise ValueError(f"Já chegou a {start}; --steps precisa ser maior")
        else:
            if any((out / n).exists() for n in ("last.pt", "best.pt", "metrics.jsonl", "tokenizer_v4.json", "run.json")):
                raise FileExistsError("Saída já contém um treino. Use --resume ou outra pasta.")

        if world > 1:
            dist.barrier()
        if chief:
            if not a.resume:
                shutil.copyfile(data.directory / "tokenizer_v4.json", out / "tokenizer_v4.json")
                (out / "run.json").write_text(json.dumps(
                    {"config": cfg.to_dict(), "settings": settings, "data": identity,
                     "init_from": a.init_from, "best_metric": metric_name}, indent=2))
            log_record(out / "metrics.jsonl", {
                "event": "resume" if a.resume else "start",
                "step": start, "target_steps": a.steps,
                "parameters": raw.count_parameters(),
                "device": str(device), "precision": precision, "world_size": world,
                "sampling": data.sampling, "best_metric": metric_name,
                "packed_document_isolation": a.packed_document_isolation,
                "packed_eval": a.packed_eval if data.sampling == "packed" else "conversation",
                "dropout": a.dropout,
                "tokens_per_step": a.batch_size * a.grad_accum * cfg.context * world,
            })
        if world > 1:
            dist.barrier()

        compiled_raw = torch.compile(raw) if a.compile and hasattr(torch, "compile") else raw
        model = DDP(compiled_raw, device_ids=[device.index] if device.type == "cuda" else None) if world > 1 else compiled_raw
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        model.train()
        t0 = time.perf_counter()
        session_targets = 0

        for step in range(start + 1, a.steps + 1):
            lr = lr_for_step(step, a.lr, a.warmup, a.decay_steps, a.min_lr_ratio)
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            mean = torch.zeros((), device=device)
            step_seed = a.seed + 1000003 * step + rank
            g = torch.Generator().manual_seed(step_seed)
            torch.manual_seed(step_seed)  # Dropout reproduzível inclusive após retomar.
            microbatches = []
            masses = []
            for _ in range(a.grad_accum):
                batch = data.sample_weighted(
                    "train", a.batch_size, cfg.context, g, device=device,
                    loss_mode=a.loss_mode, user_weight=a.user_weight,
                    packed_eos_weight=a.packed_eos_weight)
                microbatches.append(batch)
                masses.append(float(batch[4].sum().item()))
            global_mass = torch.tensor(math.fsum(masses), dtype=torch.float64, device=device)
            if world > 1:
                dist.all_reduce(global_mass, op=dist.ReduceOp.SUM)
            total_mass = global_mass.item()
            if total_mass <= 0:
                raise ValueError(f"Passo {step} sem alvos supervisionados")
            for micro, ((x, y, valid, _, w), mass) in enumerate(zip(microbatches, masses)):
                # Mesmo um microbatch sem supervisão participa do backward;
                # todos os ranks precisam sincronizar na última acumulação.
                sync = model.no_sync() if world > 1 and micro < a.grad_accum - 1 else nullcontext()
                with sync:
                    with autocast(device, precision):
                        _, loss = model(
                            x, y,
                            packed_document_isolation=a.packed_document_isolation,
                            loss_weights=w)
                        # DDP calcula a média dos gradientes dos ranks.
                        factor = mass * world / total_mass
                        scaled = loss * factor
                    mean += loss.detach().float() * factor
                    scaler.scale(scaled).backward()
                session_targets += int(valid.sum().item())

            grad, new_scale = finish_optimizer_step(
                optimizer, scaler, raw.parameters(), a.clip_grad, mean, world, step)
            if chief and new_scale is not None:
                log_record(out / "metrics.jsonl", {
                    "event": "amp_overflow", "step": step,
                    "optimizer_step_skipped": True, "new_scale": new_scale,
                })
            should_log = step % a.log_every == 0 or step == start + 1 or step == a.steps
            if should_log:
                if world > 1:
                    dist.all_reduce(mean)
                    mean /= world
                if chief:
                    elapsed = max(1e-9, time.perf_counter() - t0)
                    msg = {
                        "event": "train", "step": step, "loss": mean.item(), "lr": lr,
                        "grad_norm": grad.item() if new_scale is None else None,
                        "optimizer_step_skipped": new_scale is not None,
                        "tokens_seen": step * a.batch_size * a.grad_accum * cfg.context * world,
                        "targets_per_second": session_targets / elapsed,
                        "tokens_per_second": session_targets / elapsed,
                    }
                    if device.type == "cuda":
                        msg["peak_vram_gib"] = torch.cuda.max_memory_allocated(device) / 2**30
                    log_record(out / "metrics.jsonl", msg)

            do_eval = step % a.eval_every == 0 or step == a.steps
            do_save = step % a.save_every == 0 or step == a.steps
            do_archive = bool(a.keep_every and step % a.keep_every == 0)
            stop = False
            if do_eval or do_save or do_archive:
                if chief:
                    improved = False
                    if do_eval:
                        val_metrics = evaluate_detailed(
                            raw, data, cfg.context, a.batch_size, a.eval_batches,
                            device, precision, a.seed + 777, packed_eval=a.packed_eval)
                        score = float(val_metrics[metric_name])
                        improved = score < best
                        if improved:
                            best, stale = score, 0
                        else:
                            stale += 1
                        stop = a.patience > 0 and stale >= a.patience
                        log_record(out / "metrics.jsonl", {
                            "event": "validation", "step": step,
                            "loss": score, "perplexity": math.exp(min(score, 80)),
                            **val_metrics, "best_val": best,
                            "improved": improved, "stale": stale,
                            "eval_protocol": a.packed_eval if data.sampling == "packed" else "conversation",
                            "packed_document_isolation": a.packed_document_isolation,
                        })
                    state = {
                        "version": 1, "config": cfg.to_dict(), "settings": settings, "data": identity,
                        "step": step, "best_val": best, "stale": stale,
                        "model": raw.state_dict(), "optimizer": optimizer.state_dict(),
                        "scaler": scaler.state_dict(),
                    }
                    if improved:
                        save_atomic(state, out / "best.pt")
                    if do_save or improved or stop:
                        save_atomic(state, out / "last.pt")
                    if do_archive:
                        save_atomic(state, out / f"step-{step:08d}.pt")
                if world > 1:
                    stop_flag = torch.tensor([1 if stop else 0], device=device)
                    dist.broadcast(stop_flag, src=0)
                    stop = bool(stop_flag.item())
                    dist.barrier()

            if chief and a.generate_every and (step % a.generate_every == 0 or step == a.steps or stop):
                for example in generate_samples(raw, data, sample_prompts, a.sample_max_new_tokens, device, precision):
                    log_record(out / "metrics.jsonl", {"event": "generation", "step": step, **example})
            if stop:
                if chief:
                    print(f"Early stopping no passo {step}", flush=True)
                break

        if chief:
            print("Treinamento concluído:", out / "last.pt", flush=True)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
