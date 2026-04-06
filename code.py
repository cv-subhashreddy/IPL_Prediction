# ==============================
# IPL MATCH PREDICTION MODEL (FINAL)
# ==============================

import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# ------------------------------
# STEP 1: Load Dataset
# ------------------------------
df = pd.read_csv("matches.csv")

# ------------------------------
# TEAM NAME STANDARDIZATION
# ------------------------------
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

# Remove only Kochi
for col in ['team1', 'team2', 'winner', 'toss_winner']:
    df = df[df[col] != 'Kochi Tuskers Kerala']

df = df.reset_index(drop=True)

# ------------------------------
# STEP 2: Select Columns
# ------------------------------
df = df[['season','city','team1','team2',
         'toss_winner','toss_decision',
         'venue','winner']]

df = df[df['winner'].notna()]
df['city'] = df['city'].fillna("Unknown")

# ------------------------------
# STEP 3: Features & Target
# ------------------------------
X = df.drop(['winner','season'], axis=1)  # removed season for future prediction
y = df['winner']

# ------------------------------
# STEP 4: Encoding
# ------------------------------
X = pd.get_dummies(X)

# ------------------------------
# STEP 5: Train-Test Split
# ------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------
# STEP 6: Train Model
# ------------------------------
model = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
model.fit(X_train, y_train)

# ------------------------------
# STEP 7: Accuracy
# ------------------------------
y_pred = model.predict(X_test)
print("Model Accuracy:", accuracy_score(y_test, y_pred))




# ------------------------------
# IPL 2026 CITIES & VENUES
# ------------------------------

cities_2026 = [
    'Mumbai','Chennai','Bangalore','Hyderabad','Kolkata',
    'Delhi','Ahmedabad','Lucknow','Jaipur',
    'Chandigarh','Guwahati','Dharamshala','Raipur'
]

venues_2026 = [
    'Wankhede Stadium',
    'MA Chidambaram Stadium',
    'M Chinnaswamy Stadium',
    'Rajiv Gandhi Stadium',
    'Eden Gardens',
    'Arun Jaitley Stadium',
    'Narendra Modi Stadium',
    'Ekana Stadium',
    'Sawai Mansingh Stadium',
    'PCA Stadium',
    'Barsapara Stadium',
    'HPCA Stadium',
    'Raipur Stadium'
]

# ------------------------------
# CITY → STADIUM MAPPING (IPL 2026)
# ------------------------------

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
# STEP 8: USER INPUT (2008–2026)
# ------------------------------

def select_option(options, name):
    print(f"\nSelect {name}:")
    for i, option in enumerate(options):
        print(f"{i}: {option}")
    return options[int(input("Enter number: "))]

# Modern teams
modern_teams = [
    'Mumbai Indians','Chennai Super Kings','Royal Challengers Bangalore',
    'Kolkata Knight Riders','Delhi Capitals','Punjab Kings',
    'Rajasthan Royals','Sunrisers Hyderabad',
    'Gujarat Titans','Lucknow Super Giants'
]

# Year input
season = int(input("\nEnter Season (2008–2026): "))

if season < 2008 or season > 2026:
    print("❌ Invalid year!")
    exit()

# ------------------------------
# DATA BASED ON YEAR
# ------------------------------

if season <= 2017:
    df_year = df[df['season'] == season]
    teams = sorted(set(df_year['team1']).union(set(df_year['team2'])))
    cities = sorted(df_year['city'].unique())
    venues = sorted(df_year['venue'].unique())
else:
    teams = modern_teams
    cities = cities_2026
    venues = venues_2026

# ------------------------------
# USER SELECTION
# ------------------------------

team1 = select_option(teams, "Team 1")
team2 = select_option(teams, "Team 2")

while team1 == team2:
    print("⚠️ Choose different teams!")
    team2 = select_option(teams, "Team 2")

toss_winner = select_option([team1, team2], "Toss Winner")
toss_decision = select_option(['bat', 'field'], "Toss Decision")

# Select city
city = select_option(list(city_venue_map.keys()), "City")

# Select venue based on city
venues = city_venue_map[city]
venue = select_option(venues, "Venue")

# ------------------------------
# CREATE SAMPLE
# ------------------------------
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

# ------------------------------
# PREDICTION
# ------------------------------
prediction = model.predict(sample)

probabilities = model.predict_proba(sample)
classes = model.classes_

winner_index = list(classes).index(prediction[0])
winner_prob = probabilities[0][winner_index]

print("\n🏆 Predicted Winner:", prediction[0])
print("🎯 Winning Probability: {:.2f}%".format(winner_prob * 100))