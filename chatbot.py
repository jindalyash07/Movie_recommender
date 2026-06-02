import pandas as pd

# Load the cleaned DataFrame
df = pd.read_csv("final_movies.csv")

# Drop rows with missing values in any critical column
df.dropna(subset=["title", "overview", "actor", "director", "release_year"], inplace=True)

# Truncate overly long overviews (optional)
df['overview'] = df['overview'].str.slice(0, 512)

# Create combined metadata string for each movie
def combine_fields(row):
    return (
        f"Title: {row['title']}. "
        f"Overview: {row['overview']}. "
        f"Actor: {row['actor']}. "
        f"Director: {row['director']}. "
        f"Release Year: {int(row['release_year'])}."
    )

df["combined"] = df.apply(combine_fields, axis=1)
# 1. Install dependencies: Run in terminal once
# pip install sentence-transformers langchain gradio pandas requests python-dotenv

# 2. Imports
from langchain_community.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
import pandas as pd
import gradio as gr
import requests
from dotenv import load_dotenv
import os
from sentence_transformers import CrossEncoder
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate


# 3. Load environment variables
# 🎬 Movie Recommender Chatbot (Local, with TMDb posters)

# 1. Install dependencies (once in terminal)
# pip install sentence-transformers langchain gradio pandas requests python-dotenv



# 3. Load environment variables
load_dotenv()
TMDB_API_KEY = os.getenv("TMDB_API_KEY")

embedding_model = HuggingFaceEmbeddings(
    model_name="intfloat/e5-base-v2",
    encode_kwargs={"normalize_embeddings": True, "batch_size": 64}
)

# 4. Load Vector DB & Embeddings


vectordb = Chroma(persist_directory="movie2_vector_db", embedding_function=embedding_model)

# Load Reranker
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

# 6. Fetch poster from TMDb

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
        print(f"⚠️ Error fetching poster for '{title}': {e}")
    return ""

# 7. Search and rerank

def search_movies(user_query):
    try:
        query = "query: " + user_query.strip()
        initial_results = vectordb.similarity_search(query, k=10)
    except Exception as e:
        print(f"❌ Error in vector search: {e}")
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
### 🎮 {title} ({year})
**🎭 Lead Actor:** {actor}  
**🎮 Director:** {director}  
**📝 Summary:** {overview[:350]}{'...' if len(overview) > 350 else ''}  
{f'![Poster]({poster_url})' if poster_url else ''}
"""
            cards.append(card.strip())
        except Exception as e:
            print(f"⚠️ Error processing result: {e}")
            cards.append("⚠️ Error generating this movie card.")

    cards.append("🤔 Want more suggestions? Try another actor, director, or genre!")
    return "\n---\n".join(cards)

# 8. Gradio chatbot UI
with gr.Blocks(title="Movie Recommender") as demo:
    gr.Markdown("""
        # 🍿 Movie Recommender Chatbot
        Type anything like:
        - *"Give me movies with Robin Williams"*
        - *"Show comedy films by Adam McKay"*
        - *"I want romantic films from the 90s"*

        We’ll give you 4 personalized recommendations with posters!
    """)

    with gr.Row():
        user_input = gr.Textbox(label="🎤 Ask about movies", placeholder="e.g. Movies by Christopher Nolan", lines=2)
        submit_btn = gr.Button("🔍 Recommend")

    output_md = gr.Markdown()

    def recommend(query):
        return search_movies(query)

    submit_btn.click(fn=recommend, inputs=user_input, outputs=output_md)

# 9. Launch app on localhost
demo.launch(inbrowser=True, server_name="127.0.0.1", share=False)

