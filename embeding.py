from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer, util

load_dotenv()


model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

def find_closest(query, sentences):
    data_embeding = model.encode(sentences)
    query_embeding = model.encode(query)
    
    closest_index = 0
    closest_score = -1
    
    for index, vactor in enumerate(data_embeding):
        similarity = util.cos_sim(vactor, query_embeding).item()
        
        if similarity > closest_score:
            closest_score = similarity
            closest_index = index
    
    return sentences[closest_index]

def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]
    
    query = "i show a happy"
    # find_closest(query=query, sentences=sentences)
    
    data_embeding = model.encode(sentences)
    query_embeding = model.encode(query)
    
    closest_sentance =  util.semantic_search(query_embeding, data_embeding, top_k=2)
    
    print("closest sentance is: ", closest_sentance)

if __name__ == '__main__':
    main()