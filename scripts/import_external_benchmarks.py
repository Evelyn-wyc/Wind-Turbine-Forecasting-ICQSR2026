"""Independently score saved forecasts and import compact paper evidence."""
from pathlib import Path
import argparse
import json
import shutil
import sys
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.study.runtime import sha256
from src.competition_data import read_and_verify_test_truth

TREE=['random_forest','extra_trees','hist_gradient_boosting','lightgbm']
NEURAL=['shared_mlp','shared_gru']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir',type=Path,default=ROOT/'outputs/external_benchmarks_cpu_20261115')
    parser.add_argument('--output-dir',type=Path,default=ROOT/'evidence/external_benchmarks_cpu_20261115')
    args=parser.parse_args()
    run=ROOT/args.run_dir;out=ROOT/args.output_dir
    out.mkdir(exist_ok=True)
    records=[]; artifacts={}; differences=[];data_hashes={}
    expected=json.loads((ROOT/'data/manifest.json').read_text())['files']
    for name in ['WF1_train.csv','WF2_train.csv','WF1_test.csv','WF2_test.csv',
                 'ICQSR2026_WF1_test.xlsx','ICQSR2026_WF2_test.xlsx']:
        data_hashes[name]=sha256(ROOT/'data/raw/competition'/name)
        assert data_hashes[name]==expected[name]['sha256']
    for group,methods in [('trees',TREE),('neural',NEURAL)]:
        folder=run/('neural_final' if group=='neural' and (run/'neural_final').exists() else group)
        assert json.loads((folder/'complete.json').read_text())['success']
        saved=pd.read_csv(folder/'metrics.csv')
        assert set(saved.farm)=={'WF1','WF2','pooled'}
        assert set(saved.method)==set(methods)
        assert not saved.duplicated(['farm','method']).any()
        assert len(saved)==3*len(methods)
        dest=out/group;dest.mkdir(exist_ok=True)
        for source in folder.glob('*.py'): shutil.copy2(source,dest/source.name)
        if (folder/'sources').exists():shutil.copytree(folder/'sources',dest/'sources',dirs_exist_ok=True)
        shutil.copy2(folder/'protocol.json',dest/'protocol.json')
        for farm in ['WF1','WF2']:
            raw=ROOT/'data/raw/competition'
            test=pd.read_csv(raw/f'{farm}_test.csv',parse_dates=['Time'])
            truth=read_and_verify_test_truth(raw/f'ICQSR2026_{farm}_test.xlsx',test).astype(float)
            meta=folder/f'{farm}_data.json' if group=='trees' else folder/farm/'data.json'
            shutil.copy2(meta,dest/f'{farm}_data.json')
            metadata=json.loads(meta.read_text())
            for name,value in metadata.get('input_sha256',metadata.get('hashes',{})).items():
                assert sha256(raw/name)==value
            for method in methods:
                sub={'gong_scinetevin':'gong_student','tian_time_frequency':'tian_student'}.get(method,method)
                cell=folder/f'{farm}_{method}' if group=='trees' else folder/farm/sub
                prediction=np.load(cell/'prediction.npy').astype(float)
                assert prediction.shape==truth.shape
                assert np.isfinite(prediction).all()
                assert np.all(prediction[test['Wind Turbine Status'].to_numpy()!=8]==0)
                err=prediction-truth
                row=saved[(saved.farm==farm)&(saved.method==method)].iloc[0].to_dict()
                rmse=float(np.sqrt(np.mean(err**2)));mae=float(abs(err).mean())
                differences.extend([abs(row['rmse_kw']-rmse),abs(row['mae_kw']-mae)])
                assert max(differences)<1e-4
                assert row['rows']==len(test)
                row.update(rmse_kw=rmse,mae_kw=mae,bias_kw=float(err.mean()))
                records.append(row)
                target=dest/f'{farm}_{method}'; target.mkdir(exist_ok=True)
                for name in ['parameters.json','fit_complete.json','result.json','complete.json','history.csv']:
                    if (cell/name).exists(): shutil.copy2(cell/name,target/name)
                for name in ['prediction.npy','model.pt','model.pkl']:
                    path=cell/name
                    if path.exists(): artifacts[str(path.relative_to(ROOT))]=sha256(path)
                if method in ['gong_scinetevin','tian_time_frequency']:
                    teacher=folder/farm/('gong_teacher' if method=='gong_scinetevin' else 'tian_teacher')
                    teacher_dest=target/'teacher';teacher_dest.mkdir(exist_ok=True)
                    for name in ['fit_complete.json','history.csv']: shutil.copy2(teacher/name,teacher_dest/name)
                    artifacts[str((teacher/'model.pt').relative_to(ROOT))]=sha256(teacher/'model.pt')
        # Pooled RMSE is computed from squared errors weighted by the record counts.
        for method in methods:
            cells=[r for r in records if r['method']==method and r['farm']!='pooled']
            n=sum(r['rows'] for r in cells)
            row=dict(farm='pooled',method=method,seed=42,rows=n,
                rmse_kw=float(np.sqrt(sum(r['rows']*r['rmse_kw']**2 for r in cells)/n)),
                mae_kw=sum(r['rows']*r['mae_kw'] for r in cells)/n,
                fit_seconds=sum(r['fit_seconds'] for r in cells),predict_seconds=sum(r['predict_seconds'] for r in cells),
                model_bytes=sum(r['model_bytes'] for r in cells))
            assert n==11808
            old=saved[(saved.farm=='pooled')&(saved.method==method)].iloc[0]
            np.testing.assert_allclose([row['rmse_kw'],row['mae_kw']],[old.rmse_kw,old.mae_kw],atol=1e-4,rtol=0)
            records.append(row)
    pd.DataFrame(records).to_csv(out/'metrics.csv',index=False)
    (out/'verification.json').write_text(json.dumps(dict(complete=True,external_methods=6,
        deployment_fits=12,teacher_fits=0,seed=42,device='cpu',prediction_files_scored=12,
        scoring_max_difference_kw=max(differences),data_sha256=data_hashes,artifacts_sha256=artifacts),indent=2))
    print(pd.DataFrame(records).query('farm=="pooled"')[['method','rmse_kw','mae_kw']].to_string(index=False))


if __name__=='__main__': main()
