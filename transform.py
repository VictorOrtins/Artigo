import os

import pandas as pd

def replace_nota(nota):
    mapping = {
                '+++': 7,
                '++': 6,
                '+': 5,
                '+/-': 4,
                '-': 3,
                '--': 2,
                '---': 1
               }
    

    return mapping[nota]


results_dfs = [(pd.read_csv(os.path.join('results', file)), file) for file in os.listdir('results')]

for result_df, file_name in results_dfs:
    result_df['nota'] = result_df['nota'].apply(replace_nota)
    result_df.to_csv(os.path.join('results_novo', file_name), index=False)