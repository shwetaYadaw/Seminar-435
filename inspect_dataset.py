import pandas as pd

if __name__ == '__main__':
    df = pd.read_csv('Testing.csv')
    print('shape', df.shape)
    print('unique diseases', df['prognosis'].nunique())
    vc = df['prognosis'].value_counts()
    print('class count counts:')
    print(vc.value_counts().sort_index())
    print('top 20 diseases:')
    print(vc.head(20).to_string())
