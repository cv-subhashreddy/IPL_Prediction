import streamlit as st
import pandas as pd
import pickle

# ------------------------------
# LOAD DATA + MODEL
# ------------------------------
df = pd.read_csv("matches.csv")

# Team mapping
team_mapping = {
    'Kings XI Punjab': 'Punjab Kings',
    'Delhi Daredevils': 'Delhi Capitals',
    'Gujarat Lions': 'Gujarat Titans',
    'Rising Pune Supergiant': 'Lucknow Super Giants',
    'Rising Pune Supergiants': 'Lucknow Super Giants',
    'Pune Warriors': 'Lucknow Super Giants'
}

for col in ['team1', 'team2', 'winner', 'toss_winner']:
    df[col] = df[col].replace(team_mapping)

# Remove Kochi
for col in ['team1', 'team2', 'winner', 'toss_winner']:
    df = df[df[col] != 'Kochi Tuskers Kerala']

df = df[['season','city','team1','team2',
         'toss_winner','toss_decision',
         'venue','winner']]

df = df[df['winner'].notna()]
df['city'] = df['city'].fillna("Unknown")

# Features
X = df.drop(['winner','season'], axis=1)
y = df['winner']

X = pd.get_dummies(X)

# Train model
from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X, y)

# ------------------------------
# STREAMLIT UI
# ------------------------------
st.title("🏏 IPL Match Winner Prediction")

# Year selection
season = st.selectbox("Select Season", list(range(2008, 2027)))

# Modern teams
modern_teams = [
    'Mumbai Indians','Chennai Super Kings','Royal Challengers Bangalore',
    'Kolkata Knight Riders','Delhi Capitals','Punjab Kings',
    'Rajasthan Royals','Sunrisers Hyderabad',
    'Gujarat Titans','Lucknow Super Giants'
]

# City → Stadium map
city_venue_map = {
    'Mumbai': ['Wankhede Stadium'],
    'Chennai': ['MA Chidambaram Stadium'],
    'Bangalore': ['M Chinnaswamy Stadium'],
    'Kolkata': ['Eden Gardens'],
    'Delhi': ['Arun Jaitley Stadium'],
    'Ahmedabad': ['Narendra Modi Stadium'],
    'Hyderabad': ['Rajiv Gandhi Stadium'],
    'Lucknow': ['Ekana Stadium'],
    'Jaipur': ['Sawai Mansingh Stadium'],
    'Chandigarh': ['PCA Stadium'],
    'Guwahati': ['Barsapara Stadium'],
    'Dharamshala': ['HPCA Stadium'],
    'Raipur': ['Raipur Stadium']
}

# ------------------------------
# DYNAMIC DATA
# ------------------------------
if season <= 2017:
    df_year = df[df['season'] == season]
    teams = sorted(set(df_year['team1']).union(set(df_year['team2'])))
    cities = sorted(df_year['city'].unique())

    city = st.selectbox("Select City", cities)
    venues = sorted(df_year[df_year['city'] == city]['venue'].unique())

else:
    teams = modern_teams
    city = st.selectbox("Select City", list(city_venue_map.keys()))
    venues = city_venue_map[city]

# ------------------------------
# USER INPUT
# ------------------------------
team1 = st.selectbox("Select Team 1", teams)
team2 = st.selectbox("Select Team 2", teams)

toss_winner = st.selectbox("Toss Winner", [team1, team2])
toss_decision = st.selectbox("Toss Decision", ['bat', 'field'])

venue = st.selectbox("Select Venue", venues)

# ------------------------------
# PREDICTION BUTTON
# ------------------------------
if st.button("Predict Winner"):

    sample = pd.DataFrame({
        'team1': [team1],
        'team2': [team2],
        'toss_winner': [toss_winner],
        'toss_decision': [toss_decision],
        'city': [city],
        'venue': [venue]
    })

    sample = pd.get_dummies(sample)
    sample = sample.reindex(columns=X.columns, fill_value=0)

    prediction = model.predict(sample)
    probabilities = model.predict_proba(sample)

    classes = model.classes_
    winner_index = list(classes).index(prediction[0])
    winner_prob = probabilities[0][winner_index]

    st.success(f"🏆 Predicted Winner: {prediction[0]}")
    st.info(f"🎯 Winning Probability: {winner_prob*100:.2f}%")