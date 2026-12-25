"""Protocolos de paridade com controles para duplicatas, comprimento e seed."""
import itertools
import statistics
import numpy as np

BOS, PAD, ZERO, ONE, SEP = 257, 256, ord("0"), ord("1"), ord("=")


def enumerate_rows(low, high):
    if not 1 <= low <= high <= 16:
        raise ValueError("Enumeração limitada a 16 bits")
    for size in range(low, high + 1):
        for bits in itertools.product((ZERO, ONE), repeat=size):
            yield ([BOS, *bits, SEP], ONE if bits.count(ONE) % 2 else ZERO)


def heldout(count, maximum, fraction, seed):
    """Reserva por comprimento e rótulo, mantendo as duas classes no treino."""
    if not 2 <= maximum <= 16 or not 0 < fraction < 1:
        raise ValueError("Use fração em (0,1) e comprimento de treino entre 2 e 16")
    rng = np.random.default_rng(seed)
    pools, test = {}, []
    for size in range(1, maximum + 1):
        rows = list(enumerate_rows(size, size))
        for target in (ZERO, ONE):
            group = [r for r in rows if r[1] == target]
            rng.shuffle(group)
            # Para n=1 existe só um exemplo por classe. Ambos ficam no treino.
            k = min(len(group)-1, max(1, round(fraction * len(group))))
            test.extend(group[:k])
            pools[size, target] = group[k:]
    train = []
    for i in range(count):
        size = int(rng.integers(1, maximum+1))
        pool = pools[size, ONE if i % 2 else ZERO]
        train.append(pool[int(rng.integers(len(pool)))])
    rng.shuffle(train)
    return train, test


def partition(rows, train):
    seen = {tuple(ids) for ids, _ in train}
    unique = {tuple(ids): (ids, y) for ids, y in rows}
    unseen = [row for key, row in unique.items() if key not in seen]
    return unseen, {"unique": len(unique), "overlap": sum(tuple(ids) in seen for ids, _ in rows),
                    "unique_unseen": len(unseen)}


def summary(results):
    metrics = {}
    for key in ("train_sample", "same_length_unseen", "ood"):
        values = [r[key]["binary_choice_accuracy"] for r in results if r[key] is not None]
        metrics[key] = ({"mean": statistics.mean(values),
                         "std": statistics.stdev(values) if len(values) > 1 else None,
                         "runs": len(values)} if values else None)
    macro = [r["ood_length_macro_accuracy"] for r in results]
    metrics["ood_length_macro_accuracy"] = {
        "mean": statistics.mean(macro), "std": statistics.stdev(macro) if len(macro) > 1 else None}
    return {"event": "parity_summary", "mode": results[0]["mode"],
            "seeds": [r["seed"] for r in results], **metrics}
