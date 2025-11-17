import tiktoken

def chunk_text(text: str, max_tokens: int = 400):
    """
    Splits text into chunks of ~max_tokens using tiktoken for accurate token counting.
    """
    encoding = tiktoken.get_encoding("cl100k_base")
    tokens = encoding.encode(text)

    chunks = []
    start = 0

    while start < len(tokens):
        end = start + max_tokens
        chunk_tokens = tokens[start:end]
        chunk_text = encoding.decode(chunk_tokens)
        chunks.append(chunk_text)
        start = end

    return chunks
