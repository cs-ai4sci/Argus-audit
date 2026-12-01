"""Re-render audit heatmap using Arial, retaining the measured values/style."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True);parser.add_argument('--font-path',default='/System/Library/Fonts/Supplemental/Arial.ttf');parser.add_argument('--formats',nargs='+',choices=['png','pdf','svg'],default=['png','pdf'])
    args=parser.parse_args();out=Path(args.run_dir).resolve();font=Path(args.font_path).resolve()
    os.environ.setdefault('MPLCONFIGDIR',str(out/'mpl_cache'));os.environ.setdefault('XDG_CACHE_HOME',str(out/'cache'))
    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(font));family=font_manager.FontProperties(fname=str(font)).get_name()
    if family!='Arial':raise ValueError('Expected Arial')
    plt.rcParams.update({'font.family':'Arial','font.sans-serif':['Arial'],'font.size':9,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
    source=out/'results/audit_performance_merged.csv';df=pd.read_csv(source);config=json.loads((out/'config.json').read_text())
    columns=['exact_pair_overlap_rate','exact_sequence_overlap_rate','substrate_overlap_rate','target_wasserstein_distance','ec_level1_jsd','ec_level2_jsd','unseen_ec_rate']
    raw=df.groupby('protocol')[columns].mean().reindex(config['protocols']);lo=raw.min();span=raw.max()-lo;z=(raw-lo)/span.replace(0,np.nan)
    fig,ax=plt.subplots(figsize=(11.5,3.8))
    if args.formats==['svg']:
        im=ax.pcolormesh(np.arange(z.shape[1]+1)-.5,np.arange(z.shape[0]+1)-.5,z,cmap='Blues',vmin=0,vmax=1,shading='flat',rasterized=False)
        ax.set_xlim(-.5,z.shape[1]-.5);ax.set_ylim(z.shape[0]-.5,-.5)
    else:
        im=ax.imshow(z,cmap='Blues',vmin=0,vmax=1,aspect='auto')
    ax.set(yticks=range(4),yticklabels=['Random','Sequence-disjoint','Matched Random','Multi-constraint'],xticks=range(len(columns)),xticklabels=['Pair\noverlap','Sequence\noverlap','Substrate\noverlap','Target\nW1','EC L1\nJSD','EC L2\nJSD','Unseen\ncomplete EC'])
    for i in range(4):
        for j in range(len(columns)):ax.text(j,i,f'{raw.iloc[i,j]:.3f}',ha='center',va='center',color='white' if z.iloc[i,j]>.65 else 'black')
    colorbar=fig.colorbar(im,ax=ax,label='Column-wise min–max across protocol means')
    if colorbar.solids is not None:colorbar.solids.set_rasterized(False)
    fig.tight_layout()
    for extension in args.formats:
        target=out/'figures'/f'figure_a_protocol_audit_heatmap.{extension}';backup=target.with_name(f'figure_a_protocol_audit_heatmap_before_arial.{extension}')
        if target.exists() and not backup.exists():shutil.copy2(target,backup)
        fig.savefig(target,dpi=220,bbox_inches='tight')
    plt.close(fig)
    record={'change':'Arial typography only; same CSV, aggregation, normalization, numbers and color scale','font_path':str(font),'font_family':family,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    record['formats']=args.formats
    record_name='heatmap_svg_export.json' if args.formats==['svg'] else 'heatmap_arial_update.json'
    (out/'figures'/record_name).write_text(json.dumps(record,indent=2)+'\n')


if __name__=='__main__':main()
