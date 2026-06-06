from langchain_text_splitters import RecursiveCharacterTextSplitter

def get_splitter():
    # Targeting ~500-800 tokens with ~10-15% overlap. (800 * 0.15 = 120 tokens overlap).
    # Splitting on natural boundaries (paragraphs, headings) using default separators.
    return RecursiveCharacterTextSplitter.from_tiktoken_encoder(
        model_name="gpt-4o", # Tokenizer model
        chunk_size=800,
        chunk_overlap=120,
        separators=["\n\n", "\n", ".", " ", ""]
    )

def split_documents(docs):
    splitter = get_splitter()
    return splitter.split_documents(docs)
