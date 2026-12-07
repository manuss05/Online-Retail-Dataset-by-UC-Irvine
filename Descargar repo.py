import pandas as pd
from ucimlrepo import fetch_ucirepo

# fetch dataset 
online_retail = fetch_ucirepo(id=352) 
  
# data (as pandas dataframes) 
data=online_retail.data.original
  
# metadata 
print(online_retail.metadata) 
  
# variable information 
print(data.head()) 

ruta = 'src/data.csv'

data.to_csv(ruta)

