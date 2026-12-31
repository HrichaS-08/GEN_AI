from index import embeddings
import numpy as np

v1 = embeddings.embed_query("Cat")
v2 = embeddings.embed_query("Dog")
v3 = embeddings.embed_query("Car")

print("Dimensions: ", len(v1))
print("Vector v1: \n", v1)

def cos(a, b):
    a, b = np.array(a), np.array(b)
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

print("Similarity B/W Cat and Dog: ", round(cos(v1, v2), 2))  # ~ 0.6
print("Similarity B/W Cat and Car: ", round(cos(v1, v3), 2))  # ~ 0.0
print("Similarity B/W Dog and Car: ", round(cos(v2, v3), 2))


