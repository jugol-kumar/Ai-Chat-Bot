import hashlib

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

def generate_id(docs):
    return [hashlib.md5( doc.page_content.encode()).hexdigest() for doc in docs]

def main():
    docs = read_pdf_file("Drug_Policy.pdf")

    splitter = RecursiveCharacterTextSplitter.from_tiktoken_encoder(chunk_size=110, chunk_overlap=10)
    chunks = splitter.split_documents(docs)
    chunk_ids = generate_id(chunks)
    
    vactor_db.add_documents(chunks, ids=chunk_ids)
    
    # texts = [chunk.page_content for chunk in chunks]
    # vactors = model.embed_documents(texts)
    # print(len(vactors))
    # print(vactors[0])
 
    
    while True:
        user_input = input("Want to say ? (enter q for quit.)").strip().lower()
        if user_input == "q":
            print('Good bye')
            break
        
        retrive_chanks = vactor_db.similarity_search_with_score(user_input, k=3)


        for i, chunk in enumerate(retrive_chanks):
            print(f'document chunk: {i}.  \n')
            print(f'metadata: {chunk[0].metadata['source']}  \n')
            print(f'page: {chunk[0].metadata['page']}  \n')
            print(f'content: {chunk[0].page_content[:200]}.  \n')





if __name__ == "__main__":
    main()
