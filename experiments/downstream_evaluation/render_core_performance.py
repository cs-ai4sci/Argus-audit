"""Re-render a completed core-analysis figure using embedded Arial."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--analysis-dir',required=True)
    parser.add_argument('--figure',choices=['core_performance','validation_curves','random_split_predictions'],default='core_performance')
    parser.add_argument('--font-path',default='/System/Library/Fonts/Supplemental/Arial.ttf')
    args=parser.parse_args();root=Path(args.analysis_dir).resolve();font=Path(args.font_path).resolve()
    os.environ.setdefault('MPLCONFIGDIR',str(root/'mpl_cache'))
    os.environ.setdefault('XDG_CACHE_HOME',str(root/'font_cache'))
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import font_manager
    import matplotlib.pyplot as plt
    font_manager.fontManager.addfont(str(font))
    family=font_manager.FontProperties(fname=str(font)).get_name()
    if family!='Arial':raise ValueError(f'Expected Arial; got {family}')
    plt.rcParams.update({'font.family':'Arial','font.sans-serif':['Arial'],'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    source=root/'analysis.json';analysis=json.loads(source.read_text());aggregate=analysis['core_aggregate_mean_sample_sd']
    order=['random','sequence_disjoint','matched_random','multi_constraint'];labels=['Random','Sequence-disjoint','Matched Random','Multi-constraint'];colors=['#246a9a','#dd8540','#44876b','#a04854'];x=np.arange(4)
    history_hashes={}
    prediction_hashes={}
    if args.figure=='core_performance':
        fig,axes=plt.subplots(1,3,figsize=(11,3.7))
        for ax,metric,title in zip(axes,['rmse','r2','pcc'],['RMSE (log10 kcat)','R²','PCC']):
            ax.errorbar(x,[aggregate[p][metric]['mean'] for p in order],yerr=[aggregate[p][metric]['sd'] for p in order],fmt='none',ecolor='gray',capsize=4)
            for i,protocol in enumerate(order):
                values=aggregate[protocol][metric]['values'];ax.scatter([i-.11,i,i+.11],values,s=28,c=colors[i]);ax.scatter(i,aggregate[protocol][metric]['mean'],marker='_',s=200,c='black')
            ax.set(xticks=x,xticklabels=[label.replace(' ','\n').replace('-','-\n') for label in labels],ylabel=title);ax.spines[['top','right']].set_visible(False)
    elif args.figure=='validation_curves':
        lookup={(r['protocol'],r['split_seed']):r for r in analysis['per_run'] if r['role']=='core'}
        fig,axes=plt.subplots(1,4,figsize=(14,3.8))
        for ax,protocol,title in zip(axes,order,labels):
            for seed in [11,22,33]:
                history_path=root.parent/'raw'/f'{protocol}_{seed}_101'/'history.jsonl'
                history_hashes[str(history_path)]=hashlib.sha256(history_path.read_bytes()).hexdigest()
                history=[json.loads(line) for line in history_path.read_text().splitlines()]
                selected=lookup[protocol,seed]
                assert len(history)==50 and selected['selected_epoch']==min(history,key=lambda r:r['validation_metrics_log10']['rmse'])['epoch']
                line=ax.plot([r['epoch'] for r in history],[r['validation_metrics_log10']['rmse'] for r in history],label=f'Split {seed}')[0]
                ax.scatter(selected['selected_epoch'],selected['best_validation_rmse'],s=25,color=line.get_color())
            ax.set(title=title,xlabel='Epoch',ylabel='Validation RMSE (log10 kcat)');ax.legend(fontsize=7)
    else:
        import pandas as pd
        fig,axes=plt.subplots(1,3,figsize=(11,3.5))
        for ax,seed in zip(axes,[11,22,33]):
            path=root.parent/'raw'/f'random_{seed}_101'/'test_predictions.csv'
            prediction_hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            prediction=pd.read_csv(path)
            assert prediction.record_id.is_unique and np.isfinite(prediction[['y_true_log10','y_pred_log10']]).all().all()
            assert prediction.split_seed.eq(seed).all() and prediction.training_seed.eq(101).all() and prediction.protocol.eq('random').all()
            ax.scatter(prediction.y_true_log10,prediction.y_pred_log10,s=6,alpha=.25,rasterized=True)
            ax.plot([-7,7],[-7,7],color='gray',lw=1)
            ax.set(xlim=(-7,7),ylim=(-7,7),title=f'Random split {seed}',xlabel='Observed log10 kcat',ylabel='Predicted log10 kcat')
    fig.tight_layout()
    for extension in ['pdf','png']:
        destination=root/f'{args.figure}.{extension}';backup=root/f'{args.figure}_before_arial.{extension}'
        if destination.exists() and not backup.exists():shutil.copy2(destination,backup)
        fig.savefig(destination,dpi=200,bbox_inches='tight')
    plt.close(fig)
    record={'change':'Typography only: embedded Arial; values and plotting specification preserved','figure':args.figure,'font_path':str(font),'font_family':family,'source_analysis_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'renderer_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'history_sha256':history_hashes,'prediction_sha256':prediction_hashes}
    record_name='arial_font_update.json' if args.figure=='core_performance' else f'{args.figure}_arial_font_update.json'
    (root/record_name).write_text(json.dumps(record,indent=2)+'\n')
    print(root/f'{args.figure}.pdf')


if __name__=='__main__':main()
