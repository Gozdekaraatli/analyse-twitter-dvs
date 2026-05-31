from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import Normalizer


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "dataset" / "dataset_cleaned.xlsx"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

TOPIC_GUESSES = {
    0: "Jeux vidéo",
    1: "Sport et événements",
    2: "Énergie et environnement",
    3: "Finance et marchés"
}

def terms_overlap(term_a, term_b):
    return term_a in term_b or term_b in term_a


def select_distinct_top_terms(mean_tfidf, feature_names, limit=10, candidate_pool=50):
    ranked_indices = np.argsort(mean_tfidf)[::-1][:candidate_pool]
    selected_terms = []
    for index in ranked_indices:
        term = feature_names[index]
        if any(terms_overlap(term, chosen_term) for chosen_term in selected_terms):
            continue
        selected_terms.append(term)
        if len(selected_terms) == limit:
            break
    return selected_terms


# Lire le jeu de données et préparer la colonne de texte nettoyé pour le traitement.
df = pd.read_excel(DATA_FILE)
texts = df["clean_text"].fillna("").astype(str)

# Transformer les textes dans l’espace TF-IDF et récupérer les noms des termes.
vectorizer = TfidfVectorizer(max_features=500, ngram_range=(1, 2), min_df=3, max_df=0.85)
tfidf_matrix = vectorizer.fit_transform(texts)
feature_names = vectorizer.get_feature_names_out()

# Réduire la matrice TF-IDF à l’aide d’une DVS tronquée afin d’obtenir des représentations vectorielles de dimension réduite, puis les normaliser.
svd = TruncatedSVD(n_components=4, random_state=42)
embeddings = svd.fit_transform(tfidf_matrix)
embeddings = Normalizer(copy=False).fit_transform(embeddings)

# Effectuer la classification à l’aide de l’algorithme des k-moyennes et calculer les principaux indicateurs de qualité.
kmeans = KMeans(n_clusters=4, random_state=42, n_init=20)
labels = kmeans.fit_predict(embeddings)
silhouette = silhouette_score(embeddings, labels)

print(f"explained_variance={float(svd.explained_variance_ratio_.sum()):.6f}")
print(f"silhouette={silhouette:.6f}")

# Générer un tableau récapitulatif pour chaque cluster : taille, termes distinctifs et exemples de textes.
summary_rows = []
for cluster_id in range(4):
    member_indices = np.where(labels == cluster_id)[0]
    cluster_tfidf = tfidf_matrix[member_indices]
    mean_tfidf = np.asarray(cluster_tfidf.mean(axis=0)).ravel()
    top_terms = ", ".join(select_distinct_top_terms(mean_tfidf, feature_names))
    summary_rows.append(
        {
            "cluster": f"K{cluster_id + 1}",
            "topic_guess": TOPIC_GUESSES[cluster_id],
            "size": len(member_indices),
            "size_ratio": len(member_indices) / len(df),
            "top_terms": top_terms,
        }
    )

summary_df = pd.DataFrame(summary_rows)
summary_df.to_excel(OUTPUT_DIR / "dataset_topic_summary.xlsx", index=False)

# Préparer les noms et les couleurs des clusters pour les visualisations.
colors = plt.cm.Set2(np.linspace(0, 1, 4))
cluster_names = [f"K{i + 1}" for i in range(4)]


# Construire une représentation bidimensionnelle à l’aide de t-SNE et enregistrer la carte des clusters.
tsne = TSNE(n_components=2, random_state=42, perplexity=30, max_iter=1000)
embeddings_2d = tsne.fit_transform(embeddings)

fig, ax = plt.subplots(figsize=(15, 10))
for cluster_id in range(4):
    mask = labels == cluster_id
    ax.scatter(
        embeddings_2d[mask, 0],
        embeddings_2d[mask, 1],
        c=[colors[cluster_id]],
        label=f"{cluster_names[cluster_id]} - {TOPIC_GUESSES[cluster_id]} (n={np.sum(mask)})",
        s=90,
        alpha=0.75,
        edgecolors="black",
        linewidth=0.4,
    )

ax.set_xlabel("Dimension 1", fontsize=12)
ax.set_ylabel("Dimension 2", fontsize=12)
ax.legend(
    bbox_to_anchor=(1.05, 1),
    loc="upper left",
    fontsize=13,
    markerscale=1.1,
    borderpad=0.8,
    labelspacing=0.7,
)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "cluster_map_with_topics.png", dpi=300, bbox_inches="tight")
plt.close()
