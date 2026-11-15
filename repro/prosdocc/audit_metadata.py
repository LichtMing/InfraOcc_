"""Verify generated author metadata and derive valid camera evaluation indices."""
import argparse
import json
from pathlib import Path
import pickle
import numpy as np
from PIL import Image


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,default=Path('data/infraocc'))
    p.add_argument('--report',type=Path,required=True)
    args=p.parse_args()
    data={key:pickle.load(open(args.root/f'infraocc_infos_{key}.pkl','rb'))
          for key in ('train','val')}
    infos={key:sorted(value['infos'],key=lambda r:r['timestamp']) for key,value in data.items()}
    assert len(infos['train'])==5772 and len(infos['val'])==1970
    tokens={key:{r['token'] for r in rows} for key,rows in infos.items()}
    scenes={key:{r['scene_token'] for r in rows} for key,rows in infos.items()}
    assert not tokens['train']&tokens['val'] and not scenes['train']&scenes['val']
    assert len(scenes['train'])==215 and len(scenes['val'])==75
    bad, checked = {}, set()
    for key,rows in infos.items():
        for row in rows:
            assert Path(row['lidar_path']).is_file() and Path(row['lidar_path']).stat().st_size>0
            assert set(row['cams'])=={'CAM_FRONT','CAM_LEFT','CAM_BACK','CAM_RIGHT'}
            assert Path(row['occ_path'],'labels.npz').is_file()
            for cam in row['cams'].values():
                image=cam['data_path']
                if image in checked:
                    continue
                checked.add(image)
                try:
                    with Image.open(image) as f:
                        f.verify()
                except (OSError,ValueError) as exc:
                    bad[image]=str(exc)
    # The author stereo=True config appends one preceding reference even though
    # num_adj=0. Compute exclusions before subsetting so references do not shift.
    invalid={}
    for key,rows in infos.items():
        rejected=[]
        for i,row in enumerate(rows):
            previous=rows[max(i-1,0)]
            if previous['scene_token']!=row['scene_token']:
                previous=row
            files={c['data_path'] for r in (row,previous) for c in r['cams'].values()}
            if any(f in bad for f in files):
                rejected.append(dict(index=i,token=row['token'],bad_images=sorted(files&bad.keys())))
        invalid[key]=rejected
    if invalid['train']:
        raise RuntimeError(f'Training image failures require investigation: {invalid["train"]}')
    exclude={r['index'] for r in invalid['val']}
    valid=[i for i in range(len(infos['val'])) if i not in exclude]
    subset=dict(valid_indices=valid,excluded=invalid['val'],
                total=len(infos['val']),valid=len(valid),reference_protocol='author stereo previous-frame selection')
    (args.root/'prosd_camera_valid_indices.json').write_text(json.dumps(subset,indent=2)+'\n')
    with np.load(Path(infos['train'][0]['occ_path'])/'labels.npz') as gt:
        assert gt['semantics'].shape==(320,320,16)
        assert set(np.unique(gt['semantics'])).issubset(set(range(18))|{255})
    report=dict(complete=True,frames={k:len(v) for k,v in infos.items()},
                scenes={k:len(v) for k,v in scenes.items()},bad_images=bad,
                invalid_samples=invalid,camera_eval_valid=len(valid),
                lidar_eval_valid=1970,grid=[320,320,16],free_label=17)
    args.report.parent.mkdir(parents=True,exist_ok=True)
    args.report.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':
    main()
