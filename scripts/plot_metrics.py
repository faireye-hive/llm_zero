"""Resumo e gráfico das curvas de treino a partir de metrics.jsonl."""
import argparse
import json
from pathlib import Path


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def sparkline(values, width=40):
    if not values:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    if len(values) > width:
        step = len(values) / width
        sampled = [values[int(i * step)] for i in range(width)]
    else:
        sampled = values
    lo, hi = min(sampled), max(sampled)
    span = hi - lo
    if span <= 1e-12:
        return blocks[len(blocks) // 2] * len(sampled)
    return "".join(blocks[min(len(blocks) - 1, int((v - lo) / span * (len(blocks) - 1)))] for v in sampled)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("metrics", help="Caminho para checkpoints/.../metrics.jsonl")
    p.add_argument("--png", default=None, help="Opcional: salva gráfico PNG (requer matplotlib)")
    a = p.parse_args()

    path = Path(a.metrics)
    if not path.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {path}")
    records = load_records(path)
    train = [r for r in records if r.get("event") == "train"]
    vals = [r for r in records if r.get("event") == "validation"]

    if train:
        steps = [r["step"] for r in train]
        losses = [r["loss"] for r in train]
        tps = [r.get("tokens_per_second") or r.get("targets_per_second") for r in train]
        tps = [v for v in tps if v is not None]
        print(f"Treino: {len(train)} registros | passos {steps[0]} -> {steps[-1]}")
        print(f"  loss: inicial={losses[0]:.4f} | última={losses[-1]:.4f} | mínima={min(losses):.4f}")
        print(f"  curva: {sparkline(losses)}")
        if tps:
            print(f"  velocidade média: {sum(tps)/len(tps):.1f} tok/s (última={tps[-1]:.1f})")

    if vals:
        v_steps = [r["step"] for r in vals]
        pairs = [(r["step"], r.get("all_loss", r.get("loss"))) for r in vals]
        pairs = [(step, loss) for step, loss in pairs if loss is not None]
        v_losses = [loss for _, loss in pairs]
        bpb = [r["all_bits_per_byte"] for r in vals if "all_bits_per_byte" in r]
        print(f"Validação: {len(vals)} avaliações | passos {v_steps[0]} -> {v_steps[-1]}")
        if v_losses:
            best_i = min(range(len(v_losses)), key=lambda i: v_losses[i])
            print(f"  val_loss: inicial={v_losses[0]:.4f} | última={v_losses[-1]:.4f} | melhor={v_losses[best_i]:.4f} (passo {pairs[best_i][0]})")
            print(f"  curva:    {sparkline(v_losses)}")
        if bpb:
            print(f"  BPB:      inicial={bpb[0]:.4f} | última={bpb[-1]:.4f} | melhor={min(bpb):.4f}")

    if a.png:
        try:
            import matplotlib.pyplot as plt
        except ImportError as exc:
            raise RuntimeError("matplotlib não está instalado; omita --png para resumo em texto") from exc
        fig, ax = plt.subplots(figsize=(9, 4.5))
        if train:
            ax.plot([r["step"] for r in train], [r["loss"] for r in train], label="train loss", alpha=0.7)
        if vals:
            vs = [step for step, _ in pairs]
            vl = v_losses
            if vl:
                ax.plot(vs, vl, "o-", label="val loss")
        ax.set_xlabel("Passo")
        ax.set_ylabel("Loss")
        ax.set_title(f"Curva de treinamento — {path.parent.name}")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(a.png, dpi=150)
        print(f"Gráfico salvo em {a.png}")


if __name__ == "__main__":
    main()
