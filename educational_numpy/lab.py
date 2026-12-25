"""Etapas reproduzíveis para notebooks e terminal, usando os módulos do repositório."""
import ast
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

from prepare_chat_dataset import conversations, encode_conversation, prepare as prepare_chat
from prepare_dataset import prepare as prepare_text, sha256
from pretrain_documents import read_documents
from split_dataset import split
from tokenizer_v4 import HybridTokenizerV4
from .checkpoint_v2 import load_model
from .lab_examples import exchange
from .sampling import generate_utf8

ROOT = Path(__file__).resolve().parents[1]


def _new(stage):
    stage = Path(stage).resolve()
    if stage.exists():
        raise FileExistsError(f"{stage} já existe. Retome o treino ou escolha outro nome.")
    stage.parent.mkdir(parents=True, exist_ok=True)
    return stage


def _finish(folder, stage, plan, manifest):
    (folder / "plan.json").write_text(json.dumps(plan, indent=2, ensure_ascii=False), encoding="utf-8")
    folder.rename(stage)
    print(stage.name, "•", manifest["vocab_size"], "tokens no vocabulário")
    for part in ("train", "val"):
        print(part, manifest[part]["documents"], "documentos,", manifest[part]["tokens"], "tokens")


def base_data(source, stage, *, vocab=1024, context=192, dim=48, layers=2, repeats=1,
              heads=4, hidden=96, seed=42, fraction=.1, max_words=2):
    """TXT por linha ou JSONL por documento, inclusive código multilinha."""
    from .recursion import RecursiveConfig
    stage = _new(stage)
    kind = "jsonl" if Path(source).suffix.lower() == ".jsonl" else "txt"
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats deve ser um inteiro positivo")
    cfg = RecursiveConfig(vocab, dim=dim, layers=layers, repeats=repeats, heads=heads,
                          hidden_dim=hidden, context=context, residual_scale=repeats**-.5)
    with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        tmp = Path(tmp)
        split(source, tmp/"split", fraction, seed, deduplicate=True, input_format=kind)
        train, val = [tmp/"split"/f"{part}.{kind}" for part in ("train", "val")]
        tok = HybridTokenizerV4()
        tok.train(read_documents(train, kind), vocab_size=vocab, max_words=max_words, verbose=False)
        tok.save(tmp/"tok.json")
        work = tmp/"stage"
        manifest = prepare_text(train, val, tmp/"tok.json", work/"tokens",
                                check_normalized_overlap=True, input_format=kind)
        arch = {k: v for k, v in cfg.to_dict().items() if k not in ("vocab_size", "rope_theta", "norm_eps", "halt_threshold")}
        _finish(work, stage, dict(kind="base", seed=seed, arch=arch), manifest)


def normalize_pairs(source, path):
    """Converte pares simples sem modificar mensagens, espaços ou indentação."""
    with Path(source).open(encoding="utf-8-sig") as src, path.open("w", encoding="utf-8") as dst:
        for index, line in enumerate(src, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError(f"Esperado objeto JSON na linha {index}")
            if "messages" not in row:
                if not all(isinstance(row.get(k), str) and row[k].strip()
                           for k in ("pergunta", "resposta")):
                    raise ValueError(f"Use messages ou pergunta/resposta na linha {index}")
                row = exchange(row["pergunta"], row["resposta"])
            print(json.dumps(row, ensure_ascii=False), file=dst)


def sft_data(source, stage, base, *, seed=42, fraction=.1):
    """Importa o tokenizer da base e confere o contexto antes do ajuste."""
    stage = _new(stage)
    model, tok, _, checkpoint = load_model(base)
    context = model.cfg.context
    del model
    with tempfile.TemporaryDirectory(dir=stage.parent) as tmp:
        tmp = Path(tmp)
        path, work = tmp/"messages.jsonl", tmp/"stage"
        normalize_pairs(source, path)
        longest = max((len(encode_conversation(tok, row))-1 for row in conversations(path)), default=0)
        print("Maior conversa:", longest, "alvos. Contexto:", context)
        if longest > context:
            raise ValueError(f"Encurte as conversas ou use uma base com contexto >= {longest}.")
        with redirect_stdout(io.StringIO()):
            manifest = prepare_chat(path, work/"tokens", existing_tokenizer=checkpoint.parent/"tokenizer_v4.json",
                                    seed=seed, val_fraction=fraction)
        _finish(work, stage, dict(kind="sft", seed=seed, base=str(checkpoint.resolve()),
                                  base_hash=sha256(checkpoint)), manifest)


def _run(*args):
    command = [sys.executable, "-u", *map(str, args)]
    # Repassa o progresso ao kernel e funciona também com stdout capturado.
    with subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, encoding="utf-8") as proc:
        try:
            for line in proc.stdout:
                print(line, end="", flush=True)
            if proc.wait():
                raise subprocess.CalledProcessError(proc.returncode, command)
        except BaseException:
            if proc.poll() is None:
                proc.terminate()
            raise


def fit(stage, steps, *, resume=False, batch=4, lr=None, interval=100, accumulation=1,
        mdl="none", adaptive=False, warmup_context=0, eval_batches=0):
    """Cada etapa tem tokens e modelo próprios. A retomada usa a configuração salva."""
    stage = Path(stage).resolve()
    plan = json.loads((stage/"plan.json").read_text(encoding="utf-8"))
    if min(interval, steps) < 1:
        raise ValueError("Passos e intervalo devem ser positivos")
    out = stage/"model"
    args = ["-m", "educational_numpy.train_v5", "--data", stage/"tokens", "--output", out,
            "--steps", steps, "--save-every", min(steps, interval)]
    if resume:
        if not (out/"last.npz").is_file():
            raise FileNotFoundError("Retomada requer model/last.npz")
        return _run(*args, "--resume")
    if out.exists():
        raise FileExistsError(f"{out} existe. Use resume=True ou outra etapa.")
    base = plan["kind"] == "base"
    if lr is None:
        lr = .003 if base else .0005
    args += ["--batch-size", batch, "--grad-accum-steps", accumulation, "--seed", plan["seed"],
             "--eval-every", min(steps, interval), "--eval-batches", eval_batches,
             "--generate-every", 0, "--lr", lr, "--min-lr", lr/10, "--mdl-mode", mdl]
    if adaptive:
        args += ["--adaptive-mdl"]
    if base:
        for key, value in plan["arch"].items():
            args += ["--"+key.replace("_", "-"), value]
        args += ["--packed-document-isolation", "--loss-mode", "all"]
        if warmup_context:
            if not 2 <= warmup_context <= steps:
                raise ValueError("Use warmup_context entre 2 e steps ou zero")
            args += ["--curriculum-start", min(16, plan["arch"]["context"]),
                     "--curriculum-steps", warmup_context]
    else:
        if sha256(plan["base"]) != plan["base_hash"]:
            raise ValueError("Checkpoint base alterado depois da preparação")
        args += ["--init-from", plan["base"], "--sampling", "conversation", "--loss-mode", "assistant"]
    _run(*args)


def evaluate(stage, *, checkpoint="best", examples=2, budget=48):
    stage = Path(stage).resolve()
    path = stage/"model"/f"{checkpoint}.npz"
    _run("chat.py", "--model", path, "--eval-data", stage/"tokens", "--eval-batches", 0,
         "--examples", examples, "--max-new-tokens", budget)
    return path


def restore(source, destination):
    """Copia saídas anexadas como somente leitura, sem sobrescrever o destino."""
    source, destination = Path(source).resolve(), _new(destination)
    if source == destination or source in destination.parents:
        raise ValueError("Escolha destino fora da origem")
    for part in ("plan.json", "tokens/manifest.json", "tokens/tokenizer_v4.json",
                 "tokens/train.bin", "tokens/val.bin", "model/last.npz", "model/tokenizer_v4.json"):
        if not (source/part).is_file():
            raise FileNotFoundError(source/part)
    shutil.copytree(source, destination)


def grade(model, tok, question, expected, kind, budget=80):
    """Sinais simples para testes reservados. Nunca executa código gerado."""
    from .dialogue import Dialogue
    if kind not in ("perguntas", "chat", "raciocinio", "codigo"):
        raise ValueError("Tipo de teste inválido")
    session = Dialogue(model, tok)
    queries = [question] if isinstance(question, str) else list(question)
    if not queries:
        raise ValueError("Forneça pelo menos uma pergunta")
    for query in queries:
        answer, kept = session.ask(query, budget)
    result = dict(answer=answer, kept_turns=kept, exact=answer.strip() == expected.strip())
    if kind == "raciocinio":
        match = re.search(r"(?im)^resposta:\s*([^\n]+)\Z", answer.strip())
        result["correct_final"] = bool(match and match[1].strip() == expected.strip())
    if kind == "codigo":
        try:
            tree = ast.parse(answer)
            result["syntax_ok"] = bool(tree.body)
        except (SyntaxError, ValueError, RecursionError):
            result["syntax_ok"] = False
    return result
