import streamlit as st
import pandas as pd
import joblib
from collections import defaultdict
import spotipy
from spotipy.oauth2 import SpotifyClientCredentials

# Load models
song_cluster_pipeline = joblib.load("D:\Infotact Solutions\Sportify_Music_Recommendation_System\data\song_cluster_pipeline.pkl")
song_scaler = joblib.load("D:\Infotact Solutions\Sportify_Music_Recommendation_System\data\song_scaler.pkl")

# Spotify API credentials
sp = spotipy.Spotify(auth_manager=SpotifyClientCredentials(
    client_id="YOUR_SPOTIFY_CLIENT_ID",
    client_secret="YOUR_SPOTIFY_CLIENT_SECRET"
))

# Streamlit UI
st.title("Sportify Music Recommendation System 🎵")

song_name = st.text_input("Enter a song name:")
song_year = st.number_input("Enter the release year:", min_value=1900, max_value=2025, step=1)

if st.button("Find Similar Songs"):
    if song_name and song_year:
        st.write(f"Finding recommendations for **{song_name} ({song_year})**...")
        
        def find_song(name, year):
            results = sp.search(q=f'track: {name} year: {year}', limit=1)
            if not results['tracks']['items']:
                return None
            track = results['tracks']['items'][0]
            return track['id'], track['artists'][0]['name']
        
        track_id, artist = find_song(song_name, song_year)
        if track_id:
            song_data = pd.DataFrame([{"name": song_name, "year": song_year, "artist": artist}])
            song_vector = song_scaler.transform(song_data.select_dtypes('number'))
            distances = song_cluster_pipeline.steps[-1][1].transform(song_vector)
            recommended_songs = song_data.iloc[distances.argsort()[:5]]
            st.write("Recommended Songs:")
            st.dataframe(recommended_songs)
        else:
            st.write("Song not found in the database!")
