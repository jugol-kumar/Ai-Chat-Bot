import hashlib
import os

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader

load_dotenv()

model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2", 
    encode_kwargs={'normalize_embeddings': True}
)

llm = OpenAI(api_key=os.getenv("GROQ_API_KEY"), base_url="https://api.groq.com/openai/v1")


vactor_db = Chroma(
    collection_name="docs-knoladge-base-rag-system",
    embedding_function=model,
    persist_directory='./chroma',
    collection_metadata={'hnsw:space': 'cosine'}
)

def llm_bot(query, context):
    system_prompt = f"""
        You are a document question-answering assistant. Your only source of truth is the text inside the <context> tags, retrieved from "National Drug Policy 2016" (English version).

        ## Fallback message
        "Don't have enough information to generate this result."
 
        {context}
    """
    
    llm_response = llm.chat.completions.create(
            model="openai/gpt-oss-120b", 
            temperature=0.7,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                },
                {
                    'role': "user",
                    'content': query
                }
            ]
        )
    
    return llm_response.choices[0].message.content
    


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

        parts = []
        for i, (chunk, score) in enumerate(retrive_chanks):
            parts.append(f'[source {i+1} | Page {chunk.metadata.get('page', '?')} | Retrival score {score:.3f} \n {chunk.page_content}]')
        
        context = '\n\n-----\n\n'.join(parts)
        
        llm_response = llm_bot(user_input, context)

        print(llm_response)


if __name__ == "__main__":
    main()
