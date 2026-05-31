from pathlib import Path
import html
import re

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import Normalizer


BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset"
DATA_FILE = DATASET_DIR / "dataset.xlsx"
CLEANED_DATA_FILE = DATASET_DIR / "dataset_cleaned.xlsx"

OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


CUSTOM_STOP_WORDS = {
    "rt",
    "amp",
    "http",
    "https",
    "www",
    "com",
    "via",
}

STOP_WORDS = set(ENGLISH_STOP_WORDS).union(CUSTOM_STOP_WORDS)


def clean_tweet(tweet: str) -> str:
    if pd.isna(tweet):
        return ""

    text = html.unescape(str(tweet))

    # Supprimer les liens, les mentions et les symboles boursiers.
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"@\w+", " ", text)
    text = re.sub(r"\$[A-Za-z0-9_]+", " ", text)

    # Conserver les mots associés aux hashtags en supprimant uniquement le symbole #.
    text = text.replace("#", "")

    # Convertir en minuscules et supprimer les caractères spéciaux, les emojis et les chiffres.
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)

    words = text.split()

    # Supprimer les mots vides et les caractères isolés.
    filtered_words = [
        word
        for word in words
        if word not in STOP_WORDS and len(word) > 1
    ]

    return " ".join(filtered_words)


def main():
    # Lire le jeu de données et préparer la colonne de texte nettoyé pour le traitement.
    df = pd.read_excel(DATA_FILE)

    if "tweet" not in df.columns:
        raise ValueError(
            "La colonne 'tweet' est introuvable dans le fichier dataset.xlsx."
        )

    df["clean_text"] = df["tweet"].apply(clean_tweet)
    df.to_excel(CLEANED_DATA_FILE, index=False)

    texts = df["clean_text"].fillna("").astype(str)
    row_labels = [f"T{i + 1}" for i in range(len(df))]

    # Transformer les textes en vecteurs dans l’espace TF-IDF.
    vectorizer = TfidfVectorizer(
    max_features=500,
    ngram_range=(1, 2),
    min_df=3,
    max_df=0.85,
    )

    tfidf_matrix = vectorizer.fit_transform(texts)
    feature_names = vectorizer.get_feature_names_out()

    # Réduire la matrice TF-IDF à 4 dimensions à l’aide d’une DVS tronquée et extraire les composantes de la décomposition.
    svd = TruncatedSVD(n_components=4, random_state=42)
    u_sigma_matrix = svd.fit_transform(tfidf_matrix)
    singular_values = svd.singular_values_
    vt_matrix = svd.components_
    u_matrix = u_sigma_matrix / singular_values
    sigma_matrix = np.diag(singular_values)

    # Générer la matrice des représentations vectorielles normalisées utilisée avant l’application de l’algorithme des k-moyennes.
    normalized_embeddings = Normalizer(copy=False).fit_transform(u_sigma_matrix.copy())

    # Enregistrer la matrice TF-IDF au format tweets × termes.
    pd.DataFrame(
        tfidf_matrix.toarray(),
        index=row_labels,
        columns=feature_names,
    ).to_excel(OUTPUT_DIR / "tfidf_matrix.xlsx")

    # Enregistrer la matrice U.
    pd.DataFrame(
        u_matrix,
        index=row_labels,
        columns=[f"u{i + 1}" for i in range(u_matrix.shape[1])],
    ).to_excel(OUTPUT_DIR / "u_matrix.xlsx")

    # Enregistrer la matrice Sigma composée des valeurs singulières.
    sigma_labels = [f"s{i + 1}" for i in range(sigma_matrix.shape[0])]
    pd.DataFrame(
        sigma_matrix,
        index=sigma_labels,
        columns=sigma_labels,
    ).to_excel(OUTPUT_DIR / "sigma_matrix.xlsx")

    # Enregistrer la matrice V^T au format composantes × termes.
    pd.DataFrame(
        vt_matrix,
        index=[f"composante_{i + 1}" for i in range(vt_matrix.shape[0])],
        columns=feature_names,
    ).to_excel(OUTPUT_DIR / "vt_matrix.xlsx")

    # Enregistrer la matrice U Sigma, c’est-à-dire la représentation de dimension réduite obtenue après la DVS.
    pd.DataFrame(
        u_sigma_matrix,
        index=row_labels,
        columns=[f"us{i + 1}" for i in range(u_sigma_matrix.shape[1])],
    ).to_excel(OUTPUT_DIR / "u_sigma_matrix.xlsx")

    # Enregistrer les représentations vectorielles normalisées utilisées par l’algorithme des k-moyennes.
    pd.DataFrame(
        normalized_embeddings,
        index=row_labels,
        columns=[f"norm_{i + 1}" for i in range(normalized_embeddings.shape[1])],
    ).to_excel(OUTPUT_DIR / "normalized_embeddings_matrix.xlsx")


if __name__ == "__main__":
    main()