import os, re, warnings
import pandas as pd, numpy as np
warnings.filterwarnings('ignore')
# Folder holding the WATCH wave files; set the WATCH_DATA_DIR environment variable to override.
DATA_DIR=os.environ.get('WATCH_DATA_DIR','data')
SYD={'T1':('T1_Sydney','DATA_ENTRY'),'T2':('T2_Sydney','DATA_ENTRY'),'T3':('T3_Sydney','DATA_ENTRY'),
     'T4':('T4_Sydney','ENTRY'),'T5':('T5_Database_Sydney','ENTRY'),'T6':('T6_Database_Sydney','DATA ENTRY')}
def harm(df):
    return df.rename(columns={c:re.sub(r'^Q(?=\d+_)','',str(c).strip().lstrip('@').strip()) for c in df.columns})
def load():
    fr={}
    for w,(f,s) in SYD.items():
        d=harm(pd.read_excel(os.path.join(DATA_DIR,f'{f}.xlsx'),sheet_name=s))
        d=d[pd.to_numeric(d['STUDYID'],errors='coerce').notna()].copy()
        d['STUDYID']=pd.to_numeric(d['STUDYID']).astype(int)
        fr[w]=d
    return fr

if __name__=='__main__':
    pd.to_pickle(load(),'fr.pkl')
