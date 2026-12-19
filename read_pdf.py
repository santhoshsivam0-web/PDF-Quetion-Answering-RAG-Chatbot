from pypdf import PdfReader

pdf_path = "documents/company_policy.pdf"

reader = PdfReader(pdf_path)

for page_number, page in enumerate(reader.pages):
    text = page.extract_text()

    print(f"\nPage {page_number + 1}")
    print(text)

#Sample text for understanding Chunking

text = """
Employees receive 20 days of annual leave.
Employees receive 10 days of sick leave.
Work from home is allowed 2 days per week.
Standard working hour are 9 AM to 6PM.
"""
#Split text into chunks
chunk_size = 10


words = text.split()

chunks = []

for i in range(0, len(words), chunk_size):
    chunk = " ".join(words[i:i + chunk_size])
    chunks.append(chunk)


#Display the chunks
for index, chunk in enumerate(chunks):
    print(f"Chunk {index + 1}: {chunk}")

text = """
Employees receive 20 days of annual leave.
Employees receive 10 days of sick leave.
Work from home is allowed 2 days per week.
Standard working hours are 9 AM to 6 PM.
"""

words = text.split()

chunk_size = 10
overlap = 3

chunks = []

for i in range(0, len(words), chunk_size - overlap):
    chunk = " ".join(words[i:i + chunk_size])
    chunks.append(chunk)

for index, chunk in enumerate(chunks):
    print(f"Chunk {index + 1}: {chunk}")


#Embedding the chunks using OpenAI API
from sentence_transformers import SentenceTransformer

# Load an embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Sample sentences
sentences = [
    "Employees receive 20 days of annual leave.",
    "Workers get 20 days of vacation.",
    "The company provides sick leave."
]

# Generate embeddings
embeddings = model.encode(sentences)

# Display embeddings
for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)
    print("Embedding:", embedding[:5])
    print("Vector dimensions:", len(embedding))

#sematic Similiarity
from sentence_transformers import util

# User question
query = "How many vacation days do employees get?"

# Convert question into embedding
query_embedding = model.encode(query)

# Compare with document sentences
similarities = util.cos_sim(query_embedding, embeddings)

# Display similarity scores
for i, score in enumerate(similarities[0]):
    print(sentences[i])
    print("Similarity:", round(float(score), 4))
    print()