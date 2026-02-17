import re

def read_text(filepath: str, encoding: str = "utf-8") -> str:
    """Read and return the full text content of a file."""
    with open(filepath, "r", encoding=encoding) as f:
        return f.read()

def tokenize_text(text: str) -> list[str]:
    """Tokenize text into words and punctuation marks."""
    # Split on whitespace first to get word-ish chunks.
    chunks = text.split()
    tokens: list[str] = []

    for chunk in chunks:
        # Then split out punctuation while keeping it (including `--`).
        parts = re.split(r'([,.:;?_!"()\']|--)', chunk)
        for part in parts:
            if part:  # skip empty strings
                tokens.append(part)

    return tokens

def create_vocabulary(tokens: list[str], *, verbose: bool = False, max_print: int = 50) -> dict[str, int]:
    all_words = sorted(set(tokens))
    all_words.extend(["<|endoftext|>","<|unk|>"])
    vocab_size = len(all_words)
    vocab = {token: integer for integer, token in enumerate(all_words)}

    if verbose:
        print(vocab_size)
        for i, item in enumerate(vocab.items()):
            print(item)
            if i >= max_print:
                break

    return vocab

class SimpleTokenizerV1:
    def __init__(self, vocab: dict[str, int]):
        self.str_to_int = vocab
        self.int_to_str = {i: s for s, i in vocab.items()}

    def encode(self, text: str) -> list[int]:
        tokens = tokenize_text(text)
        preprocessed = [item if item in self.str_to_int 
                        else "<|unk|>" for item in tokens]
        return [self.str_to_int[s] for s in preprocessed]
    
    def decode(self, ids: list[int]) -> str:
        text = " ".join(self.int_to_str[i] for i in ids)
        # Remove spaces before punctuation like: "word ," -> "word,"
        text = re.sub(r"\s+([,.:;?_!\"()\'])", r"\1", text)
        # Re-join em-dash tokenization: "word -- word" -> "word--word"
        text = re.sub(r"\s*--\s*", "--", text)
        # Remove spaces after opening brackets: "( word" -> "(word"
        text = re.sub(r"([(\[{])\s+", r"\1", text)
        return text

def main() -> None:
    raw_text = read_text("the_verdict.txt")
    tokenized_text = tokenize_text(raw_text)
    vocab = create_vocabulary(tokenized_text)

    tokenizer = SimpleTokenizerV1(vocab)

    sample = raw_text[:200]
    ids = tokenizer.encode(sample)
    decoded = tokenizer.decode(ids)
    print(ids[:50])
    print(decoded[:200])

    text1 = "Hello, do you like tea"
    text2 = "In the sunlit terraces of the palace"
    text = " <|endoftext|> ".join((text1,text2))
    print(text)

    tokenizer2 = SimpleTokenizerV1(vocab)
    print(tokenizer2.encode(text))
    print(tokenizer.decode(tokenizer.encode(text)))

if __name__ == "__main__":
    main()
