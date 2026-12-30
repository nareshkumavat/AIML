import os
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
import numpy as np

load_dotenv()


def cosine_similarity(a,b):
    return np.dot(a,b)/ ( np.linalg.norm(a) * np.linalg.norm(b))


model= SentenceTransformer("all-MiniLM-L6-v2") #384 features in this model for array/vector
text=" Ai is now SuperIntelligent"

#embedding=model.encode(text)
# print(embedding.shape)
# print(embedding)

t1 ="My name is Naresh"
t2= "Sky"

v1= model.encode(t1)
v2= model.encode(t2)

print(cosine_similarity(v1,v2))