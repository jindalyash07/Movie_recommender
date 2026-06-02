# 🎬 Movie Recommender Chatbot (HF Spaces Version)

from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.schema import Document
from sentence_transformers import CrossEncoder
import gradio as gr
import pandas as pd
import requests
import os

# 1. Load TMDb API Key (set as HF secret, not .env)
TMDB_API_KEY = os.environ.get("TMDB_API_KEY")

# 2. Load CSV for metadata
df = pd.read_csv("your_movie_data.csv")  # Must include 'combined' column

# 3. Setup embedding model and reload Chroma vector DB
embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/e5-base-v2",
    encode_kwargs={"normalize_embeddings": True}
)

vectordb = Chroma(persist_directory="movie_vector_db", embedding_function=embedding_model)

# 4. Load reranker
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 5. Poster fetcher using TMDb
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
        print(f"⚠️ Poster error for '{title}': {e}")
    return ""

# 6. Search + Rerank + Format
def search_movies(user_query):
    try:
        query = "query: " + user_query.strip()
        initial_results = vectordb.similarity_search(query, k=10)
    except Exception as e:
        print(f"❌ Vector search error: {e}")
        return ["❌ Failed to search. Please try again."]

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
### 🎬 {title} ({year})
**🎭 Actor:** {actor}  
**🎬 Director:** {director}  
**📝 Summary:** {overview[:350]}{'...' if len(overview) > 350 else ''}  
{f'![Poster]({poster_url})' if poster_url else ''}
"""
            cards.append(card.strip())
        except Exception as e:
            print(f"⚠️ Card error: {e}")
            cards.append("⚠️ Error displaying this result.")

    cards.append("🔁 Want more suggestions? Try another actor, genre, or year!")
    return "\n---\n".join(cards)

# 7. Gradio UI
with gr.Blocks(title="Movie Recommender") as demo:
    gr.Markdown("""
    # 🍿 Movie Recommender Chatbot  
    Ask me anything like:  
    - *"Sci-fi movies by Nolan"*  
    - *"Romantic films from 2010"*  
    - *"Comedy movies with Will Smith"*
    """)

    with gr.Row():
        user_input = gr.Textbox(label="🎤 Ask about movies", placeholder="e.g. Action movies with Keanu Reeves", lines=2)
        submit_btn = gr.Button("🎯 Recommend")

    output_md = gr.Markdown()

    def recommend(query):
        return search_movies(query)

    submit_btn.click(fn=recommend, inputs=user_input, outputs=output_md)

demo.launch()
