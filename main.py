import os
import pandas as pd
from sentence_transformers import SentenceTransformer
import faiss
from openai import OpenAI
import gradio as gr

df = pd.read_csv("train.csv")

df = df[["Question", "Answer"]]
df = df.dropna()
df = df.drop_duplicates()
df = df.head(5000).reset_index(drop=True)

chunks = (
    "Question: "
    + df["Question"].astype(str)
    + "\nAnswer: "
    + df["Answer"].astype(str)
).tolist()

embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

chunk_embeddings = embedding_model.encode(
    chunks,
    convert_to_numpy=True,
    show_progress_bar=True
).astype("float32")

faiss.normalize_L2(chunk_embeddings)

index = faiss.IndexFlatIP(chunk_embeddings.shape[1])
index.add(chunk_embeddings)


def embed_question(question):
    question_embedding = embedding_model.encode(
        [question],
        convert_to_numpy=True
    ).astype("float32")

    faiss.normalize_L2(question_embedding)

    return question_embedding


def retrieve_top_k(question_embedding, k=3):
    distances, indices = index.search(question_embedding, k)
    return [chunks[i] for i in indices[0]]


def build_prompt(question, retrieved_chunks):
    context = "\n\n".join(retrieved_chunks)

    prompt = f"""
Answer using ONLY the context below.

If the answer is not found, reply:
I don't know based on the provided data.

Context:
{context}

Question:
{question}
"""

    return prompt


client = OpenAI(
    api_key=os.getenv("OPENROUTER_API_KEY"),
    base_url="https://openrouter.ai/api/v1"
)


def generate_answer_rag(question):

    question_embedding = embed_question(question)

    retrieved_chunks = retrieve_top_k(question_embedding)

    prompt = build_prompt(question, retrieved_chunks)

    response = client.chat.completions.create(
        model="nvidia/nemotron-3-super-120b-a12b:free",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    answer = response.choices[0].message.content

    return answer, retrieved_chunks


test_questions = [
    "What are marine toxins?",
    "What causes shellfish poisoning?",
    "What is ciguatera?"
]

for q in test_questions:

    rag_answer, retrieved_chunks = generate_answer_rag(q)

    response = client.chat.completions.create(
        model="nvidia/nemotron-3-super-120b-a12b:free",
        messages=[
            {
                "role": "user",
                "content": q
            }
        ]
    )

    no_rag_answer = response.choices[0].message.content

    print("=" * 60)
    print("Question:", q)
    print()
    print("RAG Answer:")
    print(rag_answer)
    print()
    print("Without RAG:")
    print(no_rag_answer)
    print()
    print("Retrieved Chunks:")

    for chunk in retrieved_chunks:
        print(chunk)
        print("-" * 40)


def rag_chat(question):

    answer, retrieved_chunks = generate_answer_rag(question)

    return answer, "\n\n".join(retrieved_chunks)


demo = gr.Interface(
    fn=rag_chat,
    inputs=gr.Textbox(label="Question"),
    outputs=[
        gr.Textbox(label="Answer"),
        gr.Textbox(label="Retrieved Chunks")
    ],
    title="RAG Question Answering System"
)

demo.launch()