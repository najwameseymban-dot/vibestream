import ast
import pickle
import streamlit as st
import pandas as pd
import requests
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ================= 1. PAGE CONFIGURATION =================
st.set_page_config(
    page_title="VibeStream",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ================= 2. PROFESSIONAL CSS & ANIMATION =================
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1rem !important;
        padding-bottom: 0rem !important;
    }

    .stApp {
        background: linear-gradient(-45deg, #000000, #1a0b2e, #110f16, #2d1b4e);
        background-size: 400% 400%;
        animation: gradientBG 15s ease infinite;
        color: white;
    }

    @keyframes gradientBG {
        0% { background-position: 0% 50%; }
        50% { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .movie-grid {
        display: grid;
        grid-template-columns: repeat(5, 1fr);
        gap: 15px;
        padding: 10px 0;
    }

    @media (max-width: 768px) {
        .movie-grid {
            grid-template-columns: repeat(2, 1fr);
            gap: 10px;
        }
    }

    .movie-card {
        background: rgba(255, 255, 255, 0.08);
        border-radius: 10px;
        overflow: hidden;
        border: 1px solid rgba(255, 255, 255, 0.1);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }

    .movie-card:hover {
        transform: scale(1.03);
        border-color: #8a2be2;
        box-shadow: 0 0 15px rgba(138, 43, 226, 0.4);
    }

    .movie-card img {
        width: 100%;
        aspect-ratio: 2 / 3;
        object-fit: cover;
        object-position: center top;
        display: block;
        pointer-events: none;
    }

    .movie-card {
        position: relative;
    }

    .rating-badge {
        position: absolute;
        top: 8px;
        right: 8px;
        background: rgba(0, 0, 0, 0.75);
        border: 1px solid rgba(255, 215, 0, 0.5);
        border-radius: 6px;
        padding: 2px 6px;
        font-size: 0.72rem;
        font-weight: 700;
        color: #ffd700;
        display: flex;
        align-items: center;
        gap: 3px;
    }

    .movie-title-card {
        padding: 8px 4px;
        font-size: 0.8rem;
        text-align: center;
        background: rgba(0,0,0,0.3);
        min-height: 72px;
        display: flex;
        flex-direction: column;
        justify-content: center;
    }

    .movie-title-card .movie-title {
        font-weight: 600;
        display: -webkit-box;
        -webkit-line-clamp: 2;
        -webkit-box-orient: vertical;
        overflow: hidden;
        text-overflow: ellipsis;
    }

    .movie-title-card .movie-meta {
        display: -webkit-box;
        -webkit-line-clamp: 1;
        -webkit-box-orient: vertical;
        overflow: hidden;
        text-overflow: ellipsis;
        margin-top: 3px;
        font-size: 0.7rem;
        color: #b0b0b0;
    }

    /* Fixed Brand Title to remove auto-link */
    .brand-title {
        text-align: center;
        font-size: 2.2rem;
        font-weight: 800;
        background: linear-gradient(to right, #fff, #a2a2a2);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-top: 10px;
    }

    .subtitle {
        text-align: center;
        color: #b0b0b0;
        font-size: 0.9rem;
        margin-bottom: 20px;
    }

    #MainMenu, footer, header { visibility: hidden; }

    div[data-baseweb="select"] > div {
        background: rgba(255, 255, 255, 0.08) !important;
        border-color: rgba(255, 255, 255, 0.15) !important;
    }

    /* Selectable poster grid */
    .poster-wrap img {
        border-radius: 10px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    div[data-testid="stButton"] > button {
        background: rgba(255, 255, 255, 0.08);
        border: 1px solid rgba(255, 255, 255, 0.15);
        color: white;
        font-size: 0.75rem;
        white-space: normal;
        line-height: 1.2;
        min-height: 2.6rem;
    }
    div[data-testid="stButton"] > button:hover {
        border-color: #8a2be2;
        color: #d9b8ff;
    }
    .selected-banner {
        background: rgba(138, 43, 226, 0.15);
        border: 1px solid rgba(138, 43, 226, 0.4);
        border-radius: 8px;
        padding: 10px 16px;
        margin-bottom: 15px;
        text-align: center;
        font-weight: 700;
        font-size: 1rem;
    }

    /* Red "Generate Recommendations" button */
    .st-key-generate_btn button {
        background: linear-gradient(90deg, #ff4b4b, #ff6b6b) !important;
        border: none !important;
        color: white !important;
        font-weight: 700 !important;
        font-size: 0.95rem !important;
        padding: 10px 0 !important;
        min-height: 2.8rem !important;
    }
    .st-key-generate_btn button:hover {
        filter: brightness(1.1);
        border: none !important;
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)


# ================= 3. DATA LOADING =================
@st.cache_resource
def load_data():
    try:
        movies_df = pickle.load(open("artifacts/movie_list.pkl", "rb"))

        if "tags" not in movies_df.columns:
            movies_df["tags"] = (
                movies_df["overview"].fillna("") + " " +
                movies_df["genres"].fillna("") + " " +
                movies_df["keywords"].fillna("")
            )

        cv = CountVectorizer(max_features=5000, stop_words="english")
        vectors = cv.fit_transform(movies_df["tags"]).toarray()
        similarity_matrix = cosine_similarity(vectors)

        return movies_df, similarity_matrix

    except Exception as e:
        st.error(f"Data loading error: {e}")
        return None, None


movies, similarity = load_data()


@st.cache_data
def load_movie_metadata():
    """Load genre and release-year info for every movie, used only to power the
    Genre/Year filters. Recommendations themselves still come from the
    CountVectorizer + Cosine Similarity pipeline in load_data()."""
    try:
        meta = pd.read_csv("data/tmdb_5000_movies.csv")

        def parse_genres(raw):
            try:
                return [g["name"] for g in ast.literal_eval(raw)]
            except (ValueError, SyntaxError, TypeError):
                return []

        meta["genres_list"] = meta["genres"].apply(parse_genres)
        meta["year"] = pd.to_datetime(meta["release_date"], errors="coerce").dt.year
        if "popularity" not in meta.columns:
            meta["popularity"] = 0
        if "vote_average" not in meta.columns:
            meta["vote_average"] = 0
        return meta[["id", "title", "genres_list", "year", "popularity", "vote_average"]]
    except Exception as e:
        st.warning(f"Filter genre/tahun tidak tersedia: {e}")
        return None


movie_meta = load_movie_metadata()


# ================= 4. API FUNCTIONS =================
@st.cache_data(show_spinner=False)
def fetch_movie_details(movie_id):
    """Fetch poster, release year, and genre(s) from TMDB in one call."""
    try:
        # Using st.secrets or hardcoded key for stability
        api_key = "8265bd1679663a7ea12ac168da84d2e8"
        url = f"https://api.themoviedb.org/3/movie/{movie_id}?api_key={api_key}"
        data = requests.get(url, timeout=3).json()

        poster = "https://via.placeholder.com/500x750.png?text=No+Cover"
        if data.get("poster_path"):
            poster = "https://image.tmdb.org/t/p/w500/" + data["poster_path"]

        release_date = data.get("release_date") or ""
        year = release_date[:4] if release_date else "N/A"

        genre_list = data.get("genres") or []
        genre = ", ".join(g["name"] for g in genre_list[:2]) if genre_list else "N/A"

        rating = data.get("vote_average")
        rating = round(rating, 1) if isinstance(rating, (int, float)) else "N/A"

        overview = data.get("overview") or "Sinopsis tidak tersedia."

        return poster, year, genre, rating, overview
    except Exception:
        return (
            "https://via.placeholder.com/500x750.png?text=No+Cover",
            "N/A",
            "N/A",
            "N/A",
            "Sinopsis tidak tersedia.",
        )


@st.cache_data(show_spinner=False)
def fetch_movie_cast(movie_id, limit=6):
    """Fetch the top-billed cast (name, character, photo) for a movie."""
    try:
        api_key = "8265bd1679663a7ea12ac168da84d2e8"
        url = f"https://api.themoviedb.org/3/movie/{movie_id}/credits?api_key={api_key}"
        data = requests.get(url, timeout=3).json()

        cast = []
        for c in (data.get("cast") or [])[:limit]:
            photo = (
                "https://image.tmdb.org/t/p/w300" + c["profile_path"]
                if c.get("profile_path")
                else "https://via.placeholder.com/300x450.png?text=No+Photo"
            )
            cast.append({
                "name": c.get("name") or "N/A",
                "character": c.get("character") or "N/A",
                "photo": photo,
            })
        return cast
    except Exception:
        return []


@st.dialog("🎬 Detail Film", width="large")
def show_movie_dialog(movie):
    """Popup showing full overview and top cast for a movie."""
    col_poster, col_info = st.columns([1, 2])
    with col_poster:
        st.image(movie["poster"], use_container_width=True)
    with col_info:
        st.markdown(f"### {movie['title']}")
        st.markdown(f"⭐ **{movie['rating']}**  ·  📅 {movie['year']}  ·  🎭 {movie['genre']}")
        st.write(movie.get("overview") or "Sinopsis tidak tersedia.")

    st.markdown("---")
    st.markdown("#### 🎭 Pemeran Utama")

    with st.spinner("Memuat data pemeran..."):
        cast = fetch_movie_cast(movie["movie_id"])

    if cast:
        cast_cols = st.columns(len(cast))
        for c_col, actor in zip(cast_cols, cast):
            with c_col:
                st.image(actor["photo"], use_container_width=True)
                st.caption(f"**{actor['name']}**  \nsebagai *{actor['character']}*")
    else:
        st.caption("Data pemeran tidak tersedia.")


def recommend(movie):
    index = movies[movies["title"] == movie].index[0]
    distances = sorted(
        list(enumerate(similarity[index])),
        reverse=True,
        key=lambda x: x[1]
    )

    recs = []
    for i in distances[1:11]:
        movie_id = movies.iloc[i[0]].movie_id
        poster, year, genre, rating, overview = fetch_movie_details(movie_id)
        recs.append({
            "title": movies.iloc[i[0]].title,
            "movie_id": movie_id,
            "poster": poster,
            "year": year,
            "genre": genre,
            "rating": rating,
            "overview": overview,
        })
    return recs


def fetch_poster_only(movie_id):
    """Small wrapper around fetch_movie_details() when only the poster is
    needed (genre/year/rating already known locally from the metadata CSV)."""
    poster, _, _, _, _ = fetch_movie_details(movie_id)
    return poster


# ================= 5. MAIN APP UI =================
# Brand title as Div to avoid auto-anchor links
st.markdown('<div class="brand-title">VIBESTREAM ⚡</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Stop doomscrolling. Start watching.</div>', unsafe_allow_html=True)

if "result_limit" not in st.session_state:
    st.session_state.result_limit = 15
if "last_filter" not in st.session_state:
    st.session_state.last_filter = None
if "recommendations" not in st.session_state:
    st.session_state.recommendations = None
if "selected_movie_info" not in st.session_state:
    st.session_state.selected_movie_info = None

if movies is not None and similarity is not None:

    _, col_mid, _ = st.columns([0.5, 5, 0.5])

    with col_mid:
        movie_titles = sorted(movies["title"].values)
        selected_movie = st.selectbox(
            "Cari judul film",
            movie_titles,
            index=None,
            placeholder="Cari & pilih judul film...",
            label_visibility="collapsed",
        )

        # Genre & Tahun stay pinned right under the search box so they never
        # get pushed down by long result grids. They act as extra filters on
        # top of the content-based recommendations.
        all_genres, all_years = [], []
        if movie_meta is not None:
            available_titles = set(movies["title"].values)
            filterable_meta = movie_meta[movie_meta["title"].isin(available_titles)]
            all_genres = sorted({g for glist in filterable_meta["genres_list"] for g in glist})
            all_years = sorted(
                filterable_meta["year"].dropna().unique().astype(int).tolist(),
                reverse=True,
            )

        col_genre, col_year = st.columns(2)
        with col_genre:
            selected_genre = st.selectbox("Genre", ["Semua Genre"] + all_genres, index=0)
        with col_year:
            selected_year = st.selectbox("Tahun", ["Semua Tahun"] + [str(y) for y in all_years], index=0)

        with st.container(key="generate_btn"):
            generate_clicked = st.button("🚀 Generate Recommendations", use_container_width=True)

        if generate_clicked:
            if selected_movie:
                with st.spinner("Mencari film serupa..."):
                    movie_row = movies[movies["title"] == selected_movie].iloc[0]
                    poster, year, genre, rating, overview = fetch_movie_details(movie_row.movie_id)
                    st.session_state.selected_movie_info = {
                        "title": selected_movie,
                        "movie_id": movie_row.movie_id,
                        "poster": poster,
                        "year": year,
                        "genre": genre,
                        "rating": rating,
                        "overview": overview,
                    }

                    recs = recommend(selected_movie)
                    # Apply the pinned Genre/Tahun filters on top of the
                    # content-based recommendations.
                    filtered_recs = [
                        r for r in recs
                        if (selected_genre == "Semua Genre" or selected_genre in r["genre"])
                        and (selected_year == "Semua Tahun" or str(r["year"]) == selected_year)
                    ]
                    st.session_state.recommendations = filtered_recs
            elif selected_genre == "Semua Genre" and selected_year == "Semua Tahun":
                st.warning("Silakan pilih judul film, atau pilih Genre/Tahun terlebih dahulu.")

        # Whenever the title field is empty, always clear any leftover
        # title-based results and switch to reactive Genre/Tahun browsing —
        # no button click required, so there's no dependency on click order.
        if not selected_movie:
            st.session_state.selected_movie_info = None
            st.session_state.recommendations = None

        if st.session_state.selected_movie_info:
            st.write("---")
            st.markdown('<div class="selected-banner">🎬 Film yang Kamu Pilih</div>', unsafe_allow_html=True)
            sel = st.session_state.selected_movie_info
            _, sel_col, _ = st.columns([2, 1, 2])
            with sel_col:
                sel_html = '<div class="movie-grid" style="grid-template-columns: 1fr;">'
                sel_html += '<div class="movie-card">'
                sel_html += f'<img src="{sel["poster"]}" alt="{sel["title"]}">'
                sel_html += f'<div class="rating-badge">⭐ {sel["rating"]}</div>'
                sel_html += (
                    '<div class="movie-title-card">'
                    f'<span class="movie-title">{sel["title"]}</span>'
                    f'<span class="movie-meta">{sel["year"]} • {sel["genre"]}</span>'
                    '</div>'
                )
                sel_html += '</div></div>'
                st.markdown(sel_html, unsafe_allow_html=True)
                st.write("")
                if st.button("🔍 Overview & Cast", key="sel_detail_btn", use_container_width=True):
                    show_movie_dialog(sel)

        if st.session_state.recommendations is not None:
            st.write("---")
            if len(st.session_state.recommendations) == 0:
                st.warning("⚠️ Tidak ada rekomendasi yang cocok dengan Genre/Tahun yang dipilih.")
            else:
                st.caption("Rekomendasi untuk kamu:")
                recs_list = st.session_state.recommendations
                for row_start in range(0, len(recs_list), 5):
                    row_items = recs_list[row_start:row_start + 5]
                    rec_cols = st.columns(5)
                    for i, rec in enumerate(row_items):
                        idx = row_start + i
                        with rec_cols[i]:
                            card_html = (
                                '<div class="movie-card">'
                                f'<img src="{rec["poster"]}" alt="{rec["title"]}">'
                                f'<div class="rating-badge">⭐ {rec["rating"]}</div>'
                                '<div class="movie-title-card">'
                                f'<span class="movie-title">{rec["title"]}</span>'
                                f'<span class="movie-meta">{rec["year"]} • {rec["genre"]}</span>'
                                '</div></div>'
                            )
                            st.markdown(card_html, unsafe_allow_html=True)
                            if st.button("🔍 Overview & Cast", key=f"rec_detail_{idx}", use_container_width=True):
                                show_movie_dialog(rec)

        # Reactive Genre/Tahun browsing: as soon as the title is empty and
        # either filter is set, results appear immediately — no button needed.
        if not selected_movie and (selected_genre != "Semua Genre" or selected_year != "Semua Tahun"):
            if movie_meta is None:
                st.error("⚠️ File data/tmdb_5000_movies.csv tidak ditemukan, filter Genre/Tahun tidak dapat digunakan.")
            else:
                filtered_meta = filterable_meta
                if selected_genre != "Semua Genre":
                    filtered_meta = filtered_meta[filtered_meta["genres_list"].apply(lambda g: selected_genre in g)]
                if selected_year != "Semua Tahun":
                    filtered_meta = filtered_meta[filtered_meta["year"] == int(selected_year)]

                # Most popular matches first
                filtered_meta = filtered_meta.sort_values("popularity", ascending=False)

                # Reset pagination whenever the filter changes
                filter_key = (selected_genre, selected_year)
                if st.session_state.last_filter != filter_key:
                    st.session_state.result_limit = 15
                    st.session_state.last_filter = filter_key

                st.write("---")

                if filtered_meta.empty:
                    st.warning("⚠️ Tidak ada film yang cocok dengan Genre/Tahun tersebut.")
                else:
                    st.caption(f"{len(filtered_meta)} film ditemukan untuk filter yang dipilih.")

                    page_df = filtered_meta.head(st.session_state.result_limit)

                    page_rows = list(page_df.iterrows())
                    for row_start in range(0, len(page_rows), 5):
                        row_items = page_rows[row_start:row_start + 5]
                        browse_cols = st.columns(5)
                        for i, (_, row) in enumerate(row_items):
                            pos = row_start + i
                            poster = fetch_poster_only(row["id"])
                            year_display = int(row["year"]) if pd.notna(row["year"]) else "N/A"
                            genre_display = ", ".join(row["genres_list"][:2]) if row["genres_list"] else "N/A"
                            rating_val = row.get("vote_average")
                            rating_display = f"{rating_val:.1f}" if pd.notna(rating_val) and rating_val > 0 else "N/A"

                            with browse_cols[i]:
                                card_html = (
                                    '<div class="movie-card">'
                                    f'<img src="{poster}" alt="{row["title"]}">'
                                    f'<div class="rating-badge">⭐ {rating_display}</div>'
                                    '<div class="movie-title-card">'
                                    f'<span class="movie-title">{row["title"]}</span>'
                                    f'<span class="movie-meta">{year_display} • {genre_display}</span>'
                                    '</div></div>'
                                )
                                st.markdown(card_html, unsafe_allow_html=True)
                                if st.button("🔍 Overview & Cast", key=f"browse_detail_{row['id']}_{pos}", use_container_width=True):
                                    _, _, _, _, full_overview = fetch_movie_details(row["id"])
                                    show_movie_dialog({
                                        "title": row["title"],
                                        "movie_id": row["id"],
                                        "poster": poster,
                                        "year": year_display,
                                        "genre": genre_display,
                                        "rating": rating_display,
                                        "overview": full_overview,
                                    })

                    if len(filtered_meta) > st.session_state.result_limit:
                        st.write("")
                        if st.button("Muat Lebih Banyak", use_container_width=True):
                            st.session_state.result_limit += 15
                            st.rerun()

else:
    st.error("⚠️ System Error: Data files not found.")
