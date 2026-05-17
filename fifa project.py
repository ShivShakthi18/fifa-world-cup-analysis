import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import seaborn as sns 
from scipy import stats




# data reteriving 

print("\n ====DATA RETERIVING====")
df_fifa = pd.read_csv(
    r"C:\Users\Shiva Shakthi P\Downloads\fifa_world_cup_1930_2022.csv"
)

chunks = pd.read_csv(
    r"C:\Users\Shiva Shakthi P\Downloads\population.csv",
    chunksize=100000
)

df_pop = pd.concat(chunks)
print(df_fifa.head())
# print(df_pop.head())
# print(df_fifa.describe())
# print(df_pop.describe())


# selecting and filtering
print("\n ===FILTERING AND SELECTING====")
print(df_fifa.loc[df_fifa['year'] > 1998, ['id', 'edition', 'winner']])


# handles the missing values
print(df_fifa.isnull().sum())

print("\n population filtering ")


old_countries = [
    'West Germany',
    'Czechoslovakia',
    'Yugoslavia',
    'Soviet Union'
]

df_fifa = df_fifa[
    ~df_fifa['winner'].isin(old_countries) &
    ~df_fifa['second_place'].isin(old_countries) &
    ~df_fifa['third_place'].isin(old_countries) &
    ~df_fifa['fourth_place'].isin(old_countries)
]

# Check columns first
# print(df_pop.columns)

# Select only needed years



pop_long = df_pop.rename(columns={
    'Country Name': 'country',
    'Year': 'year',
    'Value': 'population'
})

# keep needed columns only
pop_long = pop_long[['country', 'year', 'population']]

# ensure numeric year
pop_long['year'] = pd.to_numeric(pop_long['year'], errors='coerce')

# remove invalid rows
pop_long = pop_long.dropna(subset=['year'])

# convert year to int
pop_long['year'] = pop_long['year'].astype(int)

# filter years
pop_long = pop_long[
    (pop_long['year'] >= 1998) &
    (pop_long['year'] <= 2022)
]

print(pop_long.head())
# df_fifa = df_fifa[df_fifa['winner'] != ['West Germany'],['']]


countries = ['Argentina', 'Spain', 'Brazil', 'France', 'Germany', 'Italy']

filtered_winners = df_fifa[
    (df_fifa['year'] > 1998) &
    (df_fifa['winner'].isin(countries))
]


print("\n ====FEATURE ENGINEERING=====")
# grouping and aggravating 

print(df_fifa[df_fifa['year'] > 1998] \
    .groupby('winner')['id'].count() \
    .sort_values(ascending=False))


winner_counts = filtered_winners.groupby('winner').size().reset_index(name='wins')
print(filtered_winners)
print("winner counts fifa data only")
print(winner_counts)

# merge 


merged=pd.merge(
    filtered_winners,
    pop_long,
    left_on=['year','winner'],
    right_on=['year','country'],
    how='left'
)
features = merged.dropna(subset=['population']).groupby('winner').agg(
    wins=('winner', 'count'),
    avg_population=('population', 'mean')
).reset_index()

features['wins_per_million'] = features['wins'] / (features['avg_population'] / 1e6)

corr = features[['wins', 'avg_population', 'wins_per_million']].corr()
print(corr)

print(merged[['year','winner','population']].head())
print(merged[['year','winner','population']].tail())
# EDA
print("\n ====EXPLORATORLY DATA ANALYSIS====")
# understand the data 
print("\n ======UNDERSTAND THE DATA====")
print("FIFA describe:",df_fifa.describe())
print("POP describe:",df_pop.describe())

print("FIFA SHAPE:", df_fifa.shape)
print("POP SHAPE:", df_pop.shape)

print("\nFIFA INFO:")
print(df_fifa.info())

print("\nPOP INFO:")
print(df_pop.info())

# data reality check using the filtering process
print("\n======DATA CHECK=======")
print(df_fifa.isnull().sum())
print(df_pop.isnull().sum())


# univariate, multivariate, and EDA intense analysis

print("\n =====UNIVARIATE DATA ANALYSIS=====")

print(filtered_winners['winner'].value_counts())
# historical analysis whole fifa map
# df_fifa = df_fifa[df_fifa['winner'] != ['West Germany'],['Czechoslovakia'],['Yugoslavia'],['Soviet Union']]
old_countries = [
    'West Germany',
    'Czechoslovakia',
    'Yugoslavia',
    'Soviet Union'
]

df_fifa = df_fifa[
    ~df_fifa['winner'].isin(old_countries) &
    ~df_fifa['second_place'].isin(old_countries) &
    ~df_fifa['third_place'].isin(old_countries) &
    ~df_fifa['fourth_place'].isin(old_countries)
]
print(df_fifa['winner'].value_counts())
# top 4 players(historical)
print(df_fifa[['winner','second_place','third_place','fourth_place']].stack().value_counts()
)
print(filtered_winners[['winner','second_place','third_place','fourth_place']].stack().value_counts()
)

# top continents players

print(df_fifa['host_continent'].value_counts())

print("===graphs of univariate====")
df_fifa['winner'].value_counts().plot(kind='bar')
filtered_winners['winner'].value_counts().plot(kind='bar')


plt.title("World Cup Wins by Country")
plt.xlabel("Country")
plt.ylabel("Number of wins")

plt.show()

plt.plot(df_fifa['year'])
plt.title("world cup timeline")
plt.xlabel("tournament index")
plt.ylabel("year")
plt.show()



filtered_winners['winner'].value_counts().plot(kind='bar')
plt.title("World Cup Wins by Country")
plt.xlabel("Country")
plt.ylabel("Number of wins")

plt.show()



df_fifa['host_country'].value_counts().plot(kind='bar')

plt.title("Countries Hosting the World Cup")
plt.xlabel("Host Country")
plt.ylabel("Count")



plt.show()

print("\n ====BIVARIATE & MULTIVARIATE ANALYSIS====")

features = merged.groupby('winner').agg(
    wins=('winner', 'count'),
    avg_population=('population', 'mean')
).reset_index()

print(features)

plt.plot(df_fifa['year'], df_fifa['winner'], marker='o')
plt.xticks(rotation=45)
plt.title("World Cup Winners Over Time")
plt.show()

print("\n ======WHAT IS THE OUTLIER DETECTION===== ")

Q1=features['wins'].quantile(0.25)
Q3=features['wins'].quantile(0.75)
IQR=Q3-Q1

outliers=features[
    (features['wins']<Q1-1.5*IQR)|
    (features['wins']>Q3+1.5*IQR)
]

print(outliers)



print("\n ====INSIGHTS====")


print("""
      
      1. Brazil, Italy, Spain, and Germany has dominated the world cup compettitions.
      2. Population does not strongly predict the football sucess. 
      3. Football and culture within football is more important than the demographics of the country 
      that is involved in this game. 
      """)