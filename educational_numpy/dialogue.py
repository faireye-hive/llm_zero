"""Histórico efêmero. Usa os mesmos marcadores de prepare_chat_dataset."""
from .sampling import generate_utf8


def prompt_with_history(tok, question, history, context, system=None):
    """Mantém o sistema, a pergunta e o maior sufixo de turnos completos."""
    if not question.strip():
        raise ValueError("Pergunta vazia")
    special = tok.SPECIAL
    start = [special["<BOS>"]]
    if system is not None:
        start += [special["<SYSTEM>"], *tok.encode(system)]

    def turn(query):
        return [special["<USER>"], *tok.encode(query), special["<ASSISTANT>"]]

    rest = turn(question)
    if len(start) + len(rest) > context:
        raise ValueError("Sistema e pergunta excedem o contexto. Encurte a mensagem.")
    kept = 0
    for query, answer in reversed(history):
        pair = turn(query) + tok.encode(answer)
        if len(start) + len(pair) + len(rest) > context:
            break
        rest = pair + rest
        kept += 1
    return start + rest, kept


class Dialogue:
    def __init__(self, model, tok, system=None):
        self.model, self.tok, self.system = model, tok, system
        self.history = []

    def ask(self, question, max_new=64, **options):
        ids, kept = prompt_with_history(self.tok, question, self.history,
                                        self.model.cfg.context, self.system)
        answer = self.tok.decode(generate_utf8(self.model, self.tok, ids, max_new, **options))
        self.history = self.history[-kept:] if kept else []
        if answer.strip():
            self.history.append((question, answer))
        return answer, kept
