from sentence_transformers import SentenceTransformer
from pypdf import PdfReader
import numpy as np
import os

#using intfloat/e5-small-v2 model from huggingface
model = SentenceTransformer('intfloat/e5-small-v2')

# sentences = [
#     "passage: Machine learning is a field of artificial intelligence that focuses on the development of algorithms that can learn from and make predictions on data.",
#     "passage: Python is a high-level, interpreted programming language known for its readability and versatility.",
#     "passage: OpenAI is an artificial intelligence research organization that aims to ensure that artificial general intelligence benefits all of humanity.",
#     "passage: Anthropic is an AI safety and research company focused on creating reliable, interpretable, and steerable AI systems.",
#     "passage: Deep learning is a subset of machine learning that uses neural networks with many layers to model complex patterns in data."
# ]]

# using reader to read pdf file
pdf_path = "RakeenHarmainKhan_Resume_AIML.pdf"

# check if PDF exists
if not os.path.exists(pdf_path):
    raise FileNotFoundError(f"PDF file not found: {pdf_path}")

reader = PdfReader(pdf_path)

# extracting text from each page and joining them into a single string
full_text = "\n".join(
    page.extract_text() for page in reader.pages if page.extract_text()
)

# chunk size and overlap
size = 200
overlap = 50
step = size - overlap

# splitting text into chunks, with overlap, help in better context retention
sentences = [
    full_text[i:i + size]
    for i in range(0, len(full_text), step)
]

# encoding the sentences from pdf to get their embeddings
embeddings = model.encode(sentences, normalize_embeddings=True)

# example query
query = "query: what is the person's name?"

# encoding the query to get its embedding
query_embedding = model.encode([query], normalize_embeddings=True)[0]

# calculating cosine similarities between query and the passages
cosine_similarities = np.dot(embeddings, query_embedding)

# getting the index of the passage with highest cosine similarity, 
# in other words, part from the pdf that is most closest to the query, semantic or similarity search happens here
best_match = np.argmax(cosine_similarities)

print(f"Best matching passage: {sentences[best_match]}")


# if you want top k results instead of just the best match, uncomment below code, and comment above best_match code
# k = 3

# top_k = np.argsort(cosine_similarities)[-k:]

# for i in top_k[::-1]:
#     print(sentences[i])
#     print("Cosine Similarity:", cosine_similarities[i])
