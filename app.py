from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
import gradio as gr
import pandas as pd
import requests
from dotenv import load_dotenv
import os
import torch
from sentence_transformers import CrossEncoder

load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/e5-base-v2",
    encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
)

df = pd.read_csv("cleaned_movie_training_file.csv")

df["combined"] = (
    "Title: " + df["title"].fillna("") + ". " +
    "Year: " + df["release_year"].astype(str).fillna("") + ". " +
    "Actors: " + df["actor"].fillna("") + ". " +
    "Director: " + df["director"].fillna("") + ". " +
    "Overview: " + df["overview"].fillna("")
)

vectordb = Chroma(persist_directory="movie2_vector_db", embedding_function=embedding_model)
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def get_poster_url(title):
    try:
        url = "https://api.themoviedb.org/3/search/movie"
        params = {"api_key": TMDB_API_KEY, "query": title}
        response = requests.get(url, params=params)
        if response.status_code == 200 and response.json()["results"]:
            poster_path = response.json()["results"][0].get("poster_path", "")
            if poster_path:
                return f"https://image.tmdb.org/t/p/w500{poster_path}"
    except Exception as e:
        print(f"Error fetching poster for '{title}': {e}")
    return ""

def search_movies(user_query):
    try:
        query = "query: " + user_query.strip()
        initial_results = vectordb.similarity_search(query, k=10)
    except Exception as e:
        print(f"Error in vector search: {e}")
        return ["Failed to search. Please try again."]

    pairs = [[query, doc.page_content] for doc in initial_results]
    scores = reranker.predict(pairs)
    reranked = sorted(zip(initial_results, scores), key=lambda x: x[1], reverse=True)[:4]

    cards = []
    for doc, _ in reranked:
        try:
            metadata = doc.metadata
            title = metadata.get("title", "Unknown Title")
            year = metadata.get("release_year", "?")
            actor = metadata.get("actor", "Unknown")
            director = metadata.get("director", "Unknown")
            overview = metadata.get("overview", "No overview available.")
            poster_url = get_poster_url(title)

            card = f"""
### {title} ({year})
**Lead Actor:** {actor}  
**Director:** {director}  
**Summary:** {overview[:350]}{'...' if len(overview) > 350 else ''}  
{f'![Poster]({poster_url})' if poster_url else ''}
"""
            cards.append(card.strip())
        except Exception as e:
            print(f"Error processing result: {e}")
            cards.append("Error generating this movie card.")

    cards.append("Try another actor, director, or genre!")
    return "\n---\n".join(cards)

with gr.Blocks(title="Movie Recommender") as demo:
    gr.Markdown("## Movie Recommender Chatbot")

    with gr.Row():
        user_input = gr.Textbox(label="Ask about movies", placeholder="e.g. Movies by Christopher Nolan", lines=2)
        submit_btn = gr.Button("Recommend")

    output_md = gr.Markdown()

    def recommend(query):
        return search_movies(query)

    submit_btn.click(fn=recommend, inputs=user_input, outputs=output_md)

demo.launch()
