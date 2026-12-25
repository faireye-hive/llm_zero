"""Trainer NumPy V3: LR schedule, accumulation, dropout, metrics and samples."""
import argparse
import math
from pathlib import Path
import shutil
import time

import numpy as np

from config import ModelConfig
from tokenizer_v5 import SegmentationRegularizer
from .checkpoint_v2 import save, load_v3, load_v4, load_v5, load_model, restore_optimizer
from .data_v2 import DataV2
from .model import NumpyLLM
from .optimizer import AdamW
from .scheduler import LRSchedule
from .train_v2 import ARCH, DEFAULTS as V2_DEFAULTS, log
from .training_v3 import (accumulate_gradients, corpus_totals, evaluate_v3,
                          generation_examples, regularize_batch, token_byte_lengths)

DEFAULTS = {**V2_DEFAULTS, "grad_accum_steps": 1, "dropout": .1,
            "subword_dropout": 0., "generate_every": 500,
            "sample_max_new_tokens": 32, "sample_beam_width": 1, "packed_eos_weight": 1.,
            "packed_eval": "once", "packed_document_isolation": False}
COUNTERS = {"targets": 0, "assistant_targets": 0, "weighted_targets": 0.,
            "bytes": 0, "microbatches": 0}


def parse_args(version=3):
    p = argparse.ArgumentParser(description=__doc__ if version==3 else f"Trainer NumPy V{version}: objetivos experimentais MDL")
    p.add_argument("--data", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=1000, help="Total de updates desta execução, inclusive resume")
    for key in ARCH:
        p.add_argument("--"+key.replace("_", "-"), type=int)
    for key in ("batch_size", "seed", "eval_batches", "eval_every", "patience",
                "generate_every", "sample_max_new_tokens", "sample_beam_width"):
        p.add_argument("--"+key.replace("_", "-"), type=int)
    p.add_argument("--grad-accum-steps", "--grad-accum", dest="grad_accum_steps", type=int)
    for key in ("lr", "weight_decay", "clip_grad", "user_weight", "dropout", "subword_dropout"):
        p.add_argument("--"+key.replace("_", "-"), type=float)
    p.add_argument("--lr-schedule", choices=["cosine", "constant"])
    p.add_argument("--warmup-steps", type=int)
    p.add_argument("--schedule-steps", type=int, help="Horizonte fixo do scheduler, padrão: --steps inicial")
    p.add_argument("--min-lr", type=float, help="LR final absoluto (padrão: 10%% do pico)")
    p.add_argument("--loss-mode", choices=["all", "assistant", "weighted"])
    p.add_argument("--packed-eos-weight", type=float,
                   help="Peso do marcador de fim de linha no pré-treino packed (0 < peso <= 1; padrão 1)")
    p.add_argument("--sampling", choices=["auto", "conversation", "packed"])
    p.add_argument("--packed-eval", choices=["once","windows"],
                   help="Validação de texto: once não repete alvos; windows reproduz o protocolo antigo. "
                        "--eval-batches 0 avalia tudo; --resume mantém o protocolo salvo.")
    p.add_argument("--packed-document-isolation", action=argparse.BooleanOptionalAction, default=None,
                   help="Isola a atenção por documento e não pontua EOS→BOS (TXT/JSONL; padrão desativado)")
    p.add_argument("--long-conversations", choices=["error", "skip"])
    p.add_argument("--sample-prompt", action="append", help="Prompt de geração; repita para vários")
    p.add_argument("--save-every", type=int, default=100)
    p.add_argument("--keep-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=10)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true", help=f"Retoma last.npz V{version}, incluindo scheduler e contadores")
    group.add_argument("--init-from", help="Importa pesos compatíveis; novo AdamW e scheduler")
    if version >= 4:
        group.add_argument("--arch-from",help="Usa só a configuração de arquitetura, inicializando pesos aleatórios")
        p.add_argument("--mdl-mode",choices=["none","rate","quant","variational"])
        for key in ("mdl_weight","mdl_scale","quant_step","quant_strength","posterior_std"):
            p.add_argument("--"+key.replace("_","-"),type=float)
        for key in ("mdl_warmup_steps","gmm_components"):
            p.add_argument("--"+key.replace("_","-"),type=int)
        p.add_argument("--eval-quantized",action=argparse.BooleanOptionalAction,default=None)
    if version == 5:
        from .training_v5 import add_options
        add_options(p)
    a = p.parse_args()
    if min(a.steps, a.save_every, a.log_every) <= 0 or a.keep_every < 0:
        p.error("steps/save-every/log-every devem ser positivos; keep-every >= 0")
    return a


def setup_schedule(a, settings, old):
    if old:
        previous = LRSchedule.from_state(old["scheduler"])
        total = previous.total_steps if a.schedule_steps is None else a.schedule_steps
        warmup = previous.warmup_steps if a.warmup_steps is None else a.warmup_steps
        minimum = previous.min_lr if a.min_lr is None else a.min_lr
        kind = previous.kind if a.lr_schedule is None else a.lr_schedule
    else:
        total = a.steps if a.schedule_steps is None else a.schedule_steps
        warmup = min(100, total//10) if a.warmup_steps is None else a.warmup_steps
        minimum = settings["lr"]*.1 if a.min_lr is None else a.min_lr
        kind = a.lr_schedule or "cosine"
    schedule = LRSchedule(settings["lr"], minimum, warmup, total, kind)
    if old and (schedule != previous or old["scheduler"]["completed_steps"] != old["step"]):
        raise ValueError("Scheduler incompatível. Para mudar a programação, use --init-from.")
    return schedule


def progress(counters, totals):
    return {"seen_targets": counters["targets"], "seen_bytes": counters["bytes"],
            "seen_assistant_targets": counters["assistant_targets"],
            "seen_weighted_targets": counters["weighted_targets"],
            "seen_microbatches": counters["microbatches"],
            "epochs_equivalent": counters["targets"]/totals["canonical_targets"],
            "byte_epochs_equivalent": (counters["bytes"]/totals["text_bytes"]
                                       if totals["text_bytes"] else None)}


def main(version=3):
    a = parse_args(version)
    defaults=DEFAULTS
    if version >= 4:
        from .mdl_loss import DEFAULTS as MDL_DEFAULTS, MDLObjective
        from .complexity import complexity_metrics
        from .quantization import quantized_clone
        defaults={**DEFAULTS,**MDL_DEFAULTS}
    if version == 5:
        from . import training_v5 as v5
        defaults = {**defaults, **v5.DEFAULTS, "mdl_mode": "none"}
    out = Path(a.output).resolve()
    old = initial = model = path = None
    if a.resume:
        model, _, old, path = {3: load_v3, 4: load_v4, 5: load_v5}[version](out/"last.npz")
    elif a.init_from:
        model, _, initial, path = load_model(a.init_from)
    base_cfg = model.cfg.to_dict() if model is not None else ARCH
    if version >= 4 and a.arch_from:
        reference, _, _, _ = load_model(a.arch_from)
        base_cfg=reference.cfg.to_dict()
        del reference
    arch = {k: getattr(a, k) if getattr(a, k) is not None else base_cfg[k] for k in ARCH}
    # Previously saved runs selected best_val with overlapping windows. Never
    # compare that score with evaluations under a different scoring protocol.
    baseline = ({"packed_eval":"windows", "packed_eos_weight":1., "packed_document_isolation":False,
                 **old["settings"]} if old else defaults)
    s = {k: getattr(a, k) if getattr(a, k) is not None else baseline[k] for k in defaults}
    if (min(s["batch_size"], s["eval_every"], s["grad_accum_steps"], s["sample_beam_width"]) <= 0
            or min(s["eval_batches"], s["patience"], s["seed"], s["generate_every"], s["sample_max_new_tokens"]) < 0
            or not all(math.isfinite(s[k]) for k in ("lr", "weight_decay", "clip_grad",
                                                    "user_weight", "dropout", "subword_dropout"))
            or min(s["lr"], s["clip_grad"]) <= 0 or s["weight_decay"] < 0
            or not 0 <= s["user_weight"] <= 1 or not 0 <= s["dropout"] < 1
            or not 0 <= s["subword_dropout"] <= 1
            or not 0. < s["packed_eos_weight"] <= 1.):
        raise ValueError("Configuração de treinamento inválida")
    data = DataV2(a.data, arch["context"], s["sampling"], s["long_conversations"],
                  packed_eval=s["packed_eval"], packed_document_isolation=s["packed_document_isolation"])
    s["sampling"] = data.sampling
    if s["packed_eos_weight"] != 1. and data.sampling != "packed":
        raise ValueError("--packed-eos-weight é exclusivo do pré-treino packed")
    if data.sampling != "conversation" and s["loss_mode"] != "all":
        raise ValueError("assistant/weighted exigem conversas isoladas")
    default_prompts = (["Quem é você?", "O que faz free -h?", "Como aprender Python?"]
                       if data.sampling == "conversation" else
                       ["O dia está", "A criança brinca", "Eu preciso"])
    s["sample_prompts"] = (a.sample_prompt if a.sample_prompt is not None else
                           old["settings"]["sample_prompts"] if old else default_prompts)
    cfg = ModelConfig(data.tok.vocab_size, **arch,
                      **{k: base_cfg[k] for k in ("rope_theta", "norm_eps") if k in base_cfg})
    adaptive = curriculum = None
    if version == 5:
        cfg = v5.configure(a, base_cfg, cfg, s)
        curriculum = v5.Curriculum(data, s)
        if s["adaptive_mdl"]:
            adaptive = v5.AdaptiveMDL(old["adaptive_state"] if old else None)
        if initial and "repeats" not in base_cfg and model.cfg.to_dict() == {
                k: v for k, v in cfg.to_dict().items() if k not in v5.ARCH}:
            # Explicit warm start from a legacy checkpoint with matching physical blocks.
            upgraded = NumpyLLM(cfg, seed=s["seed"])
            upgraded.params = model.params
            model = upgraded
    if model is None:
        model = NumpyLLM(cfg, seed=s["seed"])
    else:
        origin = old or initial
        if cfg != model.cfg or data.identity["tokenizer_sha256"] != origin["data"]["tokenizer_sha256"]:
            raise ValueError("Arquitetura ou tokenizer diferente do checkpoint inicial")
    schedule = setup_schedule(a, s, old)
    lengths = token_byte_lengths(data.tok)
    totals = corpus_totals(data, lengths)
    mdl = MDLObjective(model,s,totals["canonical_targets"]) if version >= 4 else None
    extras=mdl.params if mdl is not None else {}
    opt = AdamW([*model.parameters(),*extras.values()], lr=s["lr"], weight_decay=s["weight_decay"])
    counters = dict(COUNTERS)
    regularizer = SegmentationRegularizer(data.tok, s["subword_dropout"]) if s["subword_dropout"] else None
    start = stale = 0
    best = None
    best_step = old.get("best_step") if old else None
    origin_info = None if initial is None else {
        "version": initial["version"], "step": initial.get("step"), "path": str(path)}
    metric = "assistant_loss" if data.sampling == "conversation" else "all_loss"
    if old:
        if baseline != s or old["data"] != data.identity or old["corpus_totals"] != totals:
            raise ValueError("Resume incompatível: configuração/dataset alterado. Use --init-from.")
        restore_optimizer(path, model, opt, old, extras)
        start, best, stale = old["step"], old["best_val"], old["stale"]
        counters = dict(old["counters"])
        if (set(counters) != set(COUNTERS) or any(not math.isfinite(v) or v < 0 for v in counters.values())
                or counters["microbatches"] != start*s["grad_accum_steps"]):
            raise ValueError("Contadores incompatíveis com a retomada")
        origin_info = old.get("init_from")
        if a.steps <= start:
            raise ValueError(f"Já está no passo {start}; aumente --steps")
    else:
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(data.token_path, out/"tokenizer_v4.json")

    logs = out/"metrics.jsonl"
    print(f"NumPy V{version}: {cfg.parameter_count():,} parâmetros | vocab={cfg.vocab_size} | "
          f"microbatch={s['batch_size']} | acumulação={s['grad_accum_steps']} | "
          f"batch efetivo={s['batch_size']*s['grad_accum_steps']} | dropout={s['dropout']} | "
          f"segmentação={s['subword_dropout']} | LR pico={schedule.peak_lr:g} | "
          f"LR mínimo={schedule.min_lr:g} | horizonte={schedule.total_steps}", flush=True)
    log(logs, {"event": "resume" if old else "start", "step": start, "target_steps": a.steps,
               "config": cfg.to_dict(), "settings": s, "scheduler": schedule.state_dict(start),
               "data": data.identity, "corpus_totals": totals, "skipped": data.skipped,
               "best_metric": metric, "init_from": origin_info, **progress(counters, totals)})

    def persist(step, better=False, archive=False):
        meta = {"version": version, "config": cfg.to_dict(), "settings": s,
                "data": data.identity, "step": step, "best_val": best, "best_metric": metric,
                "stale": stale, "scheduler": schedule.state_dict(step), "counters": dict(counters),
                "corpus_totals": totals, "init_from": origin_info}
        if version == 5:
            meta["best_step"] = best_step
        if adaptive is not None:
            meta["adaptive_state"] = adaptive.state()
        save(out/"last.npz", model, opt, meta, extras)
        if better:
            save(out/"best.npz", model, opt, meta, extras)
        if archive:
            save(out/f"step-{step:08d}.npz", model, opt, meta, extras)

    def validation(step, *, report_only=False):
        nonlocal best, stale, best_step
        val = evaluate_v3(model, data, s["batch_size"], s["eval_batches"], s["seed"]+777, lengths)
        if mdl is not None:
            val.update(complexity_metrics(model,data.identity["tokenizer_sha256"],s["quant_step"]))
            if s["eval_quantized"]:
                quantized = evaluate_v3(quantized_clone(model,s["quant_step"]),data,s["batch_size"],
                                        s["eval_batches"],s["seed"]+777,lengths)
                val.update({"quantized_"+k:v for k,v in quantized.items()})
        score = float(val[metric])
        if not math.isfinite(score):
            raise FloatingPointError("Validação não finita")
        better = stop = False
        # Off-cadence end-of-session reports must not advance best/stale.
        if not report_only:
            better = best is None or score < best
            if better:
                best, stale, best_step = score, 0, step
            else:
                stale += 1
            stop = s["patience"] > 0 and stale >= s["patience"]
        log(logs, {"event": "validation", "step": step, **val, "best_val": best,
                   "improved": better, "stale": stale, "report_only": report_only,
                   "eval_protocol": s["packed_eval"] if data.sampling=="packed" else "conversation",
                   "packed_document_isolation": data.packed_document_isolation,
                   **progress(counters, totals)})
        return better, stop

    def samples(step):
        for example in generation_examples(model, data.tok, data.sampling, s["sample_prompts"],
                                           s["sample_max_new_tokens"], s["sample_beam_width"], s["seed"]):
            log(logs, {"event": "generation", "step": step, **example})

    if not old:
        validation(0)
        persist(0, better=True)
        if s["generate_every"]:
            samples(0)

    t0 = time.perf_counter()
    session_targets = 0
    for step in range(start+1, a.steps+1):
        train_data = curriculum.at(step) if curriculum else data
        monitor = s.get("monitor_every", 0)
        if monitor and step % monitor == 0:
            model.trace = []
        batches, dropout_rngs = [], []
        for micro in range(s["grad_accum_steps"]):
            # Stateless streams keyed by optimizer update, microbatch, purpose.
            # Inference frequency and process restarts do not change training RNG.
            rng = np.random.default_rng(np.random.SeedSequence([s["seed"], step, micro, 0]))
            batch = train_data.sample("train", s["batch_size"], rng)
            if regularizer is not None:
                augment_rng = np.random.default_rng(np.random.SeedSequence([s["seed"], step, micro, 1]))
                batch = regularize_batch(train_data, batch, regularizer, augment_rng)
            batches.append(batch)
            dropout_rngs.append(np.random.default_rng(np.random.SeedSequence([s["seed"], step, micro, 2])))
        training_model=model
        if mdl is not None:
            param_rng=np.random.default_rng(np.random.SeedSequence([s["seed"],step,0,3]))
            training_model=mdl.prepare(param_rng)
        loss, weighted = accumulate_gradients(training_model, batches, s["loss_mode"], s["user_weight"],
                                              s["dropout"], dropout_rngs, s["packed_eos_weight"],
                                              packed_document_isolation=data.packed_document_isolation)
        extra_log={}
        if mdl is not None:
            multiplier = adaptive.observe(loss) if adaptive else 1.
            extra_log = mdl.add_penalty(step, multiplier)
            if adaptive:
                extra_log.update(mdl_multiplier=multiplier, train_loss_ema=adaptive.ema)
            extra_log["objective_loss"]=loss+extra_log["mdl_penalty"]
        if version == 5:
            extra_log["train_context"] = train_data.context
            if model.trace is not None:
                log(logs, {"event": "layers", "step": step, **v5.diagnostics(model)})
                model.trace = None
        opt.lr = schedule.lr_at(step)
        norm = opt.step(clip=s["clip_grad"])
        if mdl is not None:
            mdl.after_step()
        if s.get("sparsity_l1", 0.):
            extra_log["block_zero_fraction"] = v5.shrink(model, opt.lr * s["sparsity_l1"])
        real = sum(int(valid.sum()) for _, _, valid, _ in batches)
        assistant = sum(int((valid & mask).sum()) for _, _, valid, mask in batches)
        byte_count = sum(int(lengths[y[valid]].sum()) for _, y, valid, _ in batches)
        counters["targets"] += real
        counters["assistant_targets"] += assistant
        counters["weighted_targets"] += weighted
        counters["bytes"] += byte_count
        counters["microbatches"] += len(batches)
        session_targets += real
        if step == start+1 or step%a.log_every == 0 or step == a.steps:
            log(logs, {"event": "train", "step": step, "loss": loss, "grad_norm": norm,
                       "real_targets": real, "assistant_targets": assistant,
                       "weighted_targets": weighted, "lr": opt.lr, **extra_log, **progress(counters, totals),
                       "targets_per_second": session_targets/max(1e-9, time.perf_counter()-t0)})
        better = stop = False
        scheduled = step%s["eval_every"] == 0
        if scheduled or step == a.steps:
            better, stop = validation(step, report_only=not scheduled)
        archive = bool(a.keep_every and step%a.keep_every == 0)
        if better or archive or stop or step%a.save_every == 0 or step == a.steps:
            persist(step, better, archive)
        if s["generate_every"] and (step%s["generate_every"] == 0 or step == a.steps or stop):
            samples(step)
        if stop:
            print(f"Early stopping no passo {step}", flush=True)
            break
    if version == 5:
        print(f"Melhor passo agendado: {best_step} | {metric}={best:.6f}")
        if best_step == 0:
            print("Aviso: best.npz ainda contém o estado inicial. Confira a validação, "
                  "a frequência de avaliação e teste last.npz explicitamente.")
    print(f"Treino salvo: {out}/last.npz | melhor: {out}/best.npz", flush=True)


if __name__ == "__main__":
    main()
