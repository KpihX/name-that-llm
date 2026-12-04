"""Light local audit: curly-quote distribution in official train (label-free text property)."""
import pandas as pd
from pathlib import Path

p = Path('/home/kpihx/Labs/Pro/Kaggle/name-that-llm/assets/inputs/name-that-llm/train.csv')
df = pd.read_csv(p)
curly = df.text.fillna('').astype(str).str.contains(r'[’‘“”]', regex=True).to_numpy()
print('rows', len(df), 'columns', list(df.columns))
print('curly rows', int(curly.sum()), f'{curly.mean():.4%}')
tab = pd.crosstab(df['model'], curly)
tab.columns = ['no_curly', 'curly']
print(tab.to_string())
print('\nGLM rows with curly:', int(tab.loc[[m for m in tab.index if m.startswith('glm-')], 'curly'].sum()))
print('Claude rows with curly:', int(tab.loc[[m for m in tab.index if m.startswith('claude-')], 'curly'].sum()))
