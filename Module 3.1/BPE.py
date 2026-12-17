from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
trainer = BpeTrainer(vocab_size=100, special_tokens=["[UNK]", "[PAD]"])   # changed: added [PAD]
tokenizer.pre_tokenizer = Whitespace()
tokenizer.train(["words.txt"], trainer)

tokenizer.enable_padding(length=10, pad_token="[PAD]")   # new line: pad every input to length 10

text = "I am playing played player"
response = tokenizer.encode(text)

tokens         = response.tokens
token_ids      = response.ids
decoded_text   = tokenizer.decode(response.ids, skip_special_tokens=False)   # changed: show special tokens
token_count    = len(response.tokens)
attention_mask = response.attention_mask

print()
print("Tokens:", tokens)
print("Token IDs:", token_ids)
print("Decoded Text:", decoded_text)
print("Token Count:", token_count)
print("Attention Mask:", attention_mask)