"""Run the released implementation with explicit settings and isolated outputs."""
import argparse, json, os, subprocess, sys
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',choices=['main','joint'],default='main')
    p.add_argument('--datasets',nargs='+',default=['acm','blogcatalog','citeseer','cora','pubmed','reddit'])
    p.add_argument('--seeds',nargs='+',type=int,default=[42,47,58,90,100])
    p.add_argument('--alpha',type=float)
    p.add_argument('--tau',type=float)
    p.add_argument('--gpu_id',type=int,default=0)
    p.add_argument('--output_root',default='reproduction_results')
    p.add_argument('--dry-run',action='store_true')
    a=p.parse_args()
    root=Path(__file__).resolve().parent
    if a.profile=='joint' and (a.alpha is None or a.tau is None):
        p.error('joint requires explicit --alpha and --tau; no historical grid is inferred')
    settings=(300,4,None,256)
    alpha=0.2 if a.alpha is None else a.alpha
    tau=0.07 if a.tau is None else a.tau
    for dataset in a.datasets:
        if dataset not in ['acm','blogcatalog','citeseer','cora','pubmed','reddit']:
            p.error('unsupported dataset: '+dataset)
        data=root/'Data'/(dataset+'.mat')
        if not data.is_file():p.error('missing input: '+str(data))
        epochs=200 if dataset in ['cora','citeseer'] else 100
        for seed in a.seeds:
            tag=a.profile if a.profile=='main' else 'joint_alpha{}_tau{}'.format(alpha,tau)
            dest=(root/a.output_root/tag/dataset/('seed'+str(seed))).resolve()
            cmd=[sys.executable,str(root/'run.py'),'--dataset',dataset,'--data_dir',str(root/'Data'),'--seed',str(seed),
                 '--batch_size',str(settings[0]),'--subgraph_size',str(settings[1]),'--train_epoch',str(epochs),
                 '--test_rounds',str(settings[3]),'--lr','0.001','--embedding_dim','64','--threshold','8',
                 '--routing_mode','full','--routing_fusion','weighted','--beta_feat','0.6','--beta_ano','0.2','--beta_route','0.2',
                 '--alpha',str(alpha),'--tau',str(tau),'--gpu_id',str(a.gpu_id),'--exp_name','full_model',
                 '--save_root',str(dest),'--json_only','--json_result_root',str(dest/'metrics')]
            if a.profile=='joint':cmd.append('--is_sensitivity')
            print(json.dumps({'dataset':dataset,'seed':seed,'command':cmd},ensure_ascii=False),flush=True)
            if a.dry_run:continue
            dest.mkdir(parents=True,exist_ok=True)
            (dest/'command.json').write_text(json.dumps(cmd,indent=2),encoding='utf-8')
            with (dest/'run.log').open('w',encoding='utf-8') as log:
                subprocess.run(cmd,cwd=str(root),stdout=log,stderr=subprocess.STDOUT,check=True)

if __name__=='__main__':main()
