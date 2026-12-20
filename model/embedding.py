from torch import nn

class TokenEmbedding(nn.Embedding):
    """IDs -> vetores; a matriz também é usada pelo LM Head."""
    def __init__(self, vocab_size, dim):
        super().__init__(vocab_size, dim)
