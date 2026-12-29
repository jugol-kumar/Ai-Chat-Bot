from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

load_dotenv()

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2", 
    encode_kwargs={'normalize_embeddings': True}
)

vactor_db = Chroma(
    collection_name="docs-knoladge-base-rag-system",
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)

def read_pdf_file(file_name):
    docs = []

    reader = PdfReader(file_name)

    for index, page in enumerate(reader.pages):
        doc = Document(
            page_content=page.extract_text() or "",
            metadata={"source": file_name, "page": index + 1},
        )
        docs.append(doc)

    return docs


def main():
    docs = read_pdf_file("Drug_Policy.pdf")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=110, chunk_overlap=10)
    chunks = splitter.split_documents(docs)
    vactor_db.add_documents(chunks)
    
    # texts = [chunk.page_content for chunk in chunks]
    # vactors = model.embed_documents(texts)
    # print(len(vactors))
    # print(vactors[0])

    vactor_list = vactor_db.get()    
    
    print(len(vactor_list['documents']))
    print(vactor_list['documents'][0])

    


if __name__ == "__main__":
    main()
