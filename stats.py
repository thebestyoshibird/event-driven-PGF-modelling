import pickle as pkl
import pandas as pd
import numpy as np
from sim_sweep_v2 import *

summary_df = load_sweep(out_dir="sweep_results", tag="pu_pe_ph", which="summary_df")
pd.set_option('display.max_rows', None)

# summary_df = summary_df.loc[summary_df['P undetected'].isin([0.0025, 0.0125])]

# print(summary_df.columns)

# print(summary_df[['P homeless', 'P exit', 'P undetected', 'Simulation']].head())
print(summary_df.groupby(['P undetected','P homeless', 'P exit']).agg({'Frac Undetected Chronic': ['mean'],
                                                                        '# Undetected Chronic': ['mean']}))

# print(summary_df['Frac Undetected Chronic'])