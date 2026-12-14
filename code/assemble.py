from design import *
def table():
    with (OUT/'risk_rows.tex').open('w') as f:
        for r in read('table.csv'):
            n=format(int(r['n']),',').replace(',','{,}')
            f.write(' $'+n+'$ & '+' & '.join(f"{float(r[k]):.3f}" for k in ['SA_z0','SA_z8','RAVR_z8'])+r' \\'+'\n')
        f.write('\\bottomrule\n')

if __name__ == '__main__':
    table()
