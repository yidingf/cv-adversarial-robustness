"""Verify union metric and rejection of invalid result sets."""
import csv, json, subprocess, sys, tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def call(run,out,allow=True):
    args=[sys.executable,str(ROOT/'summarize.py'),str(run),'--out',str(out)]
    if allow: args+=['--allow-smoke']
    return subprocess.run(args,capture_output=True,text=True)

with tempfile.TemporaryDirectory() as temp:
    d=Path(temp); run=d/'fixture'; run.mkdir()
    (run/'metadata.json').write_text(json.dumps(dict(model='fixture',protocol_hash='fixture',sample_indices=[0,1],attacks=['FGSM','PGD'],smoke=True)))
    (run/'COMPLETE').touch()
    write_csv(run/'summary.csv',[dict(model='fixture',attack=a,clean_accuracy=1,subset_clean_accuracy=1,robust_accuracy=.5) for a in ['FGSM','PGD']])
    rows=[dict(attack=a,sample_index=i,clean_correct=1,robust_correct=int((a=='FGSM')==(i==0))) for a in ['FGSM','PGD'] for i in [0,1]]
    write_csv(run/'per_image.csv',rows)
    result=call(run,d/'valid'); assert result.returncode==0,result.stderr
    row=next(csv.DictReader((d/'valid/main_table.csv').open()))
    assert float(row['worst_case_accuracy'])==0, 'Union must differ from minimum aggregate (.5)'
    assert call(run,d/'blocked',False).returncode!=0
    (run/'COMPLETE').unlink(); assert call(run,d/'incomplete').returncode!=0
    (run/'COMPLETE').touch(); write_csv(run/'per_image.csv',rows[:-1]); assert call(run,d/'missing').returncode!=0
print('PASS: union metric, smoke exclusion, incomplete run, missing row')
