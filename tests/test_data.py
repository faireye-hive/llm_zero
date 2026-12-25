import tempfile
from pathlib import Path
import unittest
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("Requer o backend opcional PyTorch") from exc
from split_dataset import split
from tokenizer_v4 import HybridTokenizerV4,read_lines,selftest
from prepare_dataset import prepare
from data import TokenDataset

class DataTests(unittest.TestCase):
    def test_tokenizer(self):
        selftest()

    def test_split_encode_shift_and_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            source=d/"input.txt"
            source.write_text("".join(f"Linha única {i}. Olá 😃!\n"*2 for i in range(80)),encoding="utf-8")
            split(source,d/"split",.2,42)
            train=d/"split/train.txt"
            val=d/"split/val.txt"
            self.assertFalse(set(read_lines(train))&set(read_lines(val)))
            tok=HybridTokenizerV4()
            tok.train(read_lines(train),vocab_size=512,verbose=False)
            tok.save(d/"tok.json")
            prepare(train,val,d/"tok.json",d/"data")
            data=TokenDataset(d/"data")
            x,y=data.batch("train",4,8,torch.Generator().manual_seed(2))
            self.assertTrue(torch.equal(x[:,1:],y[:,:-1]))
            # Corromper o arquivo sem mudar o tamanho deve ser detectado.
            with open(d/"data/train.bin","r+b") as f:
                f.write(b"\xff\xff\xff\xff")
            with self.assertRaises(ValueError):
                TokenDataset(d/"data")

if __name__=="__main__":
    unittest.main()
