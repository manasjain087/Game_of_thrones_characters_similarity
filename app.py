import streamlit as st
import pandas as pd
import os
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE
import plotly.express as px

st.set_page_config(page_title="Game of Thrones Character Recommender", layout="wide")

st.title("⚔️ Game of Thrones Character Recommender")

# Load Data
df = pd.read_json("script-bag-of-words.json")

# Create dialogue dictionary
dialogue = {}

for index, row in df.iterrows():
    for item in row['text']:
        if item['name'] in dialogue:
            dialogue[item['name']] += item['text'] + " "
        else:
            dialogue[item['name']] = item['text'] + " "

# Convert to DataFrame
new_df = pd.DataFrame(
    dialogue.items(),
    columns=["character", "words"]
)

# Create Embeddings
cv = CountVectorizer(stop_words='english')
embeddings = cv.fit_transform(new_df['words']).toarray()

# Similarity Matrix
similarity = cosine_similarity(embeddings)

# ======================
# TSNE Visualization
# ======================

embeddings = embeddings.astype('float64')

tsne = TSNE(
    n_components=2,
    random_state=123,
    perplexity=5
)

z = tsne.fit_transform(embeddings)

new_df['x'] = z[:, 0]
new_df['y'] = z[:, 1]

# Plot Graph
st.subheader("Character Relationship Map")

fig = px.scatter(
    new_df,
    x="x",
    y="y",
    color="character",
    hover_name="character",
    title="Game of Thrones Characters"
)

st.plotly_chart(fig, use_container_width=True)

import os

def get_image_path(character):
    path = f"images of characters/{character}.jpg"

    if os.path.exists(path):
        return path

    return None



# ======================
# Recommendation Section
# ======================

st.subheader("Find Similar Characters")

selected_character = st.selectbox(
    "Choose Character",
    sorted(new_df['character'].unique())
)

def recommend(character):
    idx = new_df[new_df['character'] == character].index[0]

    distances = similarity[idx]

    chars = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommendations = []

    for i in chars:
        recommendations.append(
            new_df.iloc[i[0]].character
        )

    return recommendations

if st.button("Recommend"):
    result = recommend(selected_character)

    st.success(f"Characters similar to {selected_character}")

    for i, char in enumerate(result, start=1):
        st.write(f"{i}. {char}")