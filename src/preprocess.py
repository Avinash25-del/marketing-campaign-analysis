def preprocess(df):
    df = df.dropna()
    df['CTR'] = df['clicks'] / df['impressions']
    df['Conversion_Rate'] = df['conversions'] / df['clicks']
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df