import sentencepiece as spm

text = "I am playing played player"     # changed: includes unknown words
max_length = 15                          # new: pad every input to length 10

# SentencePiece supports two algorithms: "bpe" and "unigram"
for algo in ["bpe", "unigram"]:
    print("=" * 50)
    print("Algorithm:", algo.upper())
    print("=" * 50)

    # Train the model (hard_vocab_limit=False avoids errors on a tiny corpus)
    spm.SentencePieceTrainer.train(
        input="words.txt",
        model_prefix=f"sp_{algo}",
        vocab_size=30,
        model_type=algo,
        hard_vocab_limit=False,
        pad_id=3,                        # changed: reserve an ID for padding
        pad_piece="[PAD]",                # changed: name of the padding token
        minloglevel=2                    # new: hides the training logs
    )

    sp = spm.SentencePieceProcessor()
    sp.load(f"sp_{algo}.model")

    tokens    = sp.encode(text, out_type=str)
    token_ids = sp.encode(text, out_type=int)

    # new: pad to max_length and build the attention mask
    real_count     = len(token_ids)
    pad_count      = max_length - real_count
    attention_mask = [1] * real_count + [0] * pad_count
    tokens         = tokens + ["[PAD]"] * pad_count
    token_ids      = token_ids + [sp.pad_id()] * pad_count

    decoded_text = sp.decode(token_ids)
    token_count  = len(tokens)

    print()
    print("Tokens:", tokens)
    print("Token IDs:", token_ids)
    print("Decoded Text:", decoded_text)
    print("Token Count:", token_count)
    print("Attention Mask:", attention_mask)
    print()