from pathlib import Path
import json
nb=json.loads(Path('notebooks/ACA1_Holguin_Rivera.ipynb').read_text())
ns={'__name__':'__main__'}
for cell in nb['cells']:
    if cell['cell_type']!='code':continue
    source=''.join(cell['source'])
    if 'files.download' in source:continue
    exec(compile(source,'ACA1','exec'),ns)
