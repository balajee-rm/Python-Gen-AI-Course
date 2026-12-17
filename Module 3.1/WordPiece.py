from tokenizers import Tokenizer, decoders
from tokenizers.models import WordPiece
from tokenizers.trainers import WordPieceTrainer
from tokenizers.pre_tokenizers import Whitespace

tokenizer = Tokenizer(WordPiece(unk_token="[UNK]"))
trainer = WordPieceTrainer(vocab_size=100, special_tokens=["[UNK]", "[PAD]"])   # changed: added [PAD]
tokenizer.pre_tokenizer = Whitespace()
tokenizer.decoder = decoders.WordPiece()      # joins "##" pieces back into words
tokenizer.train(["words.txt"], trainer)

tokenizer.enable_padding(length=10, pad_token="[PAD]")   # new line: pad every input to length 10

text = "I am playing played player players"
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