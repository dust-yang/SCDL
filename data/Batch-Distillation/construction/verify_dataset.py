"""Check window labels, Erlang kernels, reconstruction and group isolation."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from build_dataset import HISTORY, STAGES, kernel


def verify(root: Path):
    params = json.loads((root/'results/parameters.json').read_text(encoding='utf-8'))
    manifest = json.loads((root/'labels/manifest.json').read_text(encoding='utf-8'))
    with (root/'results'/'segments.csv').open(encoding='utf-8') as f:
        segments = list(csv.DictReader(f))
    assert len(segments) == 119
    W = int(params['output_window_s'])
    first = int(params['first_window_start_idx'])
    assert (W, first, HISTORY, STAGES) == (240, 410, 320, 11)
    assert params['synthetic_mode_delay_range_s'] == [30,90]

    counts=Counter();window_counts=Counter();groups={}
    ranges=[];deltas=[];mass_error=0.;kernel_error=0.;reconstruction_error=0.
    mismatch=0;first_mode=[];references=0;new_boundary_abnormal=0;all_boundary_abnormal=0
    physical_boundary_abnormal=0;total_edges=0;zero_runs=0;max_kernel_tail=0.

    for row in segments:
        role=row['role'];run=row['segment_id'];counts[role]+=1
        group='/'.join(row['source_key'].split('/')[:2])
        assert groups.setdefault(group,role)==role, 'Operating point crosses splits'
        with np.load(root/'semi-synthetic'/role/(run+'.npz')) as a:
            x=a['x'].astype(np.float64);y=a['y'].astype(np.float64)
            assert np.array_equal(a['time_s'],np.arange(len(x)))
            assert np.array_equal(a['valid_history'],np.arange(len(x))>=first)
        with np.load(root/'GT'/role/(run+'.npz')) as a:
            d=a['window_tau_seconds'];start=a['window_start_idx'];end=a['window_end_idx_exclusive']
            qrows=a['q_kernel'];target=a['process_target_seconds']
        with np.load(root/'labels'/role/(run+'.npz')) as a:
            assert np.array_equal(a['window_start_idx'],start)
            assert np.array_equal(a['window_end_idx_exclusive'],end)
            if role=='DL':
                refs=a['reference_window_index'];labels=a['reference_tau_seconds']
                assert np.array_equal(labels,d[refs]);references+=len(refs)
            else:
                assert set(a.files)=={'window_start_idx','window_end_idx_exclusive'}
        n=len(d)
        assert n == int(row['n_windows']) == max(0,(len(x)-first)//W)
        assert qrows.shape == (n,HISTORY+1)
        assert start.tolist()==(first+np.arange(n)*W).tolist()
        assert end.tolist()==(start+W).tolist()
        assert len(target)==n
        assert np.issubdtype(d.dtype,np.integer)
        assert np.all((d>=30)&(d<=90))
        if not n:
            zero_runs+=1
            continue
        first_mode.append(int(d[0]))
        ranges.extend(d.tolist())
        window_counts[role]+=n
        delta=np.diff(d.astype(int))
        assert np.all(np.abs(delta)<=6)
        deltas.extend(delta.tolist())
        for j,(s,e,mode) in enumerate(zip(start,end,d)):
            mode=int(mode);s=int(s);e=int(e)
            assert s>=HISTORY
            q=qrows[j].astype(np.float64)
            expected=kernel(mode)
            assert int(np.argmax(q))==mode
            assert q[mode]>q[max(mode-1,0)] and q[mode]>q[min(mode+1,HISTORY)]
            kernel_error=max(kernel_error,float(np.max(np.abs(q-expected))))
            mass_error=max(mass_error,abs(q.sum()-1.0))
            max_kernel_tail=max(max_kernel_tail,float(q[-1]))
            calc=np.convolve(x[s-HISTORY:e],q,mode='valid')
            reconstruction_error=max(reconstruction_error,float(np.max(np.abs(calc-y[s:e]))))
            # Nearby kernel modes must be distinct for the observed x.
            if mode>30:
                candidate=np.convolve(x[s-HISTORY:e],kernel(mode-1),mode='valid')
                if np.mean((candidate-calc)**2) < 1e-14:
                    mismatch+=1
            if j:
                total_edges+=1
                typical=max(float(np.quantile(np.abs(np.diff(y[s-80:s])),.90)),1e-5)
                actual=abs(float(y[s]-y[s-1]))/typical
                old_q=kernel(int(d[j-1]))
                no_switch=float(np.convolve(x[s-HISTORY:s+1],old_q,mode='valid')[0])
                base=abs(no_switch-float(y[s-1]))/typical
                all_boundary_abnormal += actual>3
                physical_boundary_abnormal += base>3
                new_boundary_abnormal += actual>3 and base<=3

    assert counts==Counter({'DL':20,'UL_train':75,'UL_test':24})
    assert window_counts==Counter({'DL':459,'UL_train':1716,'UL_test':454})
    assert references==manifest['reference_count']==37
    assert mass_error<1e-6 and kernel_error<1e-6 and reconstruction_error<1e-6
    assert mismatch==0, f'Adjacent candidate kernels observationally identical: {mismatch}'
    report={
      'status':'PASS', 'records':sum(counts.values()),'runs_by_split':dict(counts),
      'windows_by_split':dict(window_counts),'total_windows':sum(window_counts.values()),
      'DL_reference_count':references,'valid_window_s':W,
      'actual_kernel_mode_range_s':[min(ranges),max(ranges)],
      'unique_kernel_modes':len(set(ranges)),
      'maximum_adjacent_mode_change_s':max(map(abs,deltas)) if deltas else 0,
      'changed_window_fraction':float(np.mean(np.asarray(deltas)!=0)),
      'baseline_kernel_mode_s':params['baseline_kernel_mode_s'],
      'maximum_kernel_sum_error':mass_error,
      'maximum_saved_kernel_error':kernel_error,
      'maximum_window_reconstruction_error':reconstruction_error,
      'adjacent_mode_near_identical_windows':mismatch,
      'boundary_changes_checked':total_edges,
      'boundary_ratio_above_3':all_boundary_abnormal,
      'boundary_ratio_above_3_without_switch':physical_boundary_abnormal,
      'boundary_ratio_above_3_due_to_switch_only':new_boundary_abnormal,
      'runs_without_windows':zero_runs
    }
    (root/'results'/'verification.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--dataset',type=Path,default=Path('.'))
    verify(p.parse_args().dataset)
