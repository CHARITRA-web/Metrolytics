import pandas as pd 
def clean_data(df):
    # convert date column into datetime formate 
    df['date'] = pd.to_datetime(df['date'])

    #remove partial records 
    df = df[df['is_partial']==False].copy()

    #reset index 
    df.reset_index(drop = True,inplace = True)
    return df 