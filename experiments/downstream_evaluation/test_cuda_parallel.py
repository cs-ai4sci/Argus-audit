"""CPU-only integration checks for parallel scheduling and failure isolation."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


class ParallelSchedulerTests(unittest.TestCase):
    def test_selected_plan_finishes_without_launching_excluded_jobs(self):
        with tempfile.TemporaryDirectory() as temp:
            out,command=self.fixture(Path(temp))
            (out/'parallel_control.json').write_text(json.dumps({'workers':2,'selected_runs':['p1_11_101']}))
            subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
            result=json.loads((out/'matrix_status.json').read_text())
            self.assertEqual(result['status'],'completed_selected_plan')
            self.assertEqual(result['selected_plan']['completed_runs'],1)
            self.assertEqual(result['selected_plan']['excluded_pending_runs'],2)
            self.assertEqual([j['status'] for j in result['runs']],['pending','completed','pending'])
            self.assertFalse((out/'p0_11_101').exists())
            self.assertFalse((out/'p2_11_101').exists())

    def test_priority_skips_completed_jobs_and_keeps_remaining_order(self):
        import importlib.util
        module_dir = str(Path(__file__).parent)
        sys.path.insert(0, module_dir)
        try:
            from run_cuda_parallel import next_pending
            with tempfile.TemporaryDirectory() as temp:
                control=Path(temp)/'control.json'
                control.write_text(json.dumps({'priority_runs':['done_11_101','target_11_101']}))
                jobs=[{'protocol':p,'split_seed':11,'training_seed':101,'status':s} for p,s in [('normal','pending'),('done','completed'),('target','pending')]]
                self.assertEqual(next_pending(jobs,control)['protocol'],'target')
                jobs[2]['status']='running'
                self.assertEqual(next_pending(jobs,control)['protocol'],'normal')
                control.write_text('{"priority_runs":["x","x"]}')
                with self.assertRaises(ValueError):next_pending(jobs,control)
        finally:sys.path.remove(module_dir)

    def fixture(self, root, fail=False):
        source = Path(__file__).with_name('run_cuda_parallel.py')
        shutil.copyfile(source, root/source.name)
        (root/'run_cuda_matrix.py').write_text('''import json,os,hashlib
from pathlib import Path
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,v):
 t=Path(str(p)+'.tmp');t.write_text(json.dumps(v));os.replace(t,p)
def verify_result(directory,*args):
 r=json.loads((Path(directory)/'result.json').read_text());assert r['status']=='completed';return {'status':'verified'}
''')
        (root/'dlkcat_adapter.py').write_text('''import argparse,json,time,sys
from pathlib import Path
p=argparse.ArgumentParser()
for k in ['prepared-dir','output-dir','protocol','split-seed','training-seed','config']:p.add_argument('--'+k)
a=p.parse_args();d=Path(a.output_dir);d.mkdir(exist_ok=False)
if a.protocol=='fail':sys.exit(7)
time.sleep(.2);(d/'result.json').write_text(json.dumps({'status':'completed'}))
''')
        config = root/'config.json'; config.write_text('{"device":"cuda","epochs":1}')
        split = root/'split.csv'; split.write_text('immutable split')
        import hashlib
        sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
        out = root/'matrix';out.mkdir()
        jobs = [{'protocol': 'fail' if fail and i==0 else f'p{i}', 'split_seed':11,'training_seed':101,
                 'status':'pending','entry':{'file':str(split),'sha256':sha(split)}} for i in range(3)]
        status={'status':'running','pid':99999999,'config_sha256':sha(config),'total_runs':3,'runs':jobs}
        (out/'matrix_status.json').write_text(json.dumps(status))
        command=[sys.executable,str(root/'run_cuda_parallel.py'),'--output-dir',str(out),
                 '--prepared-dir',str(root),'--config',str(config),'--workers','1' if fail else '2',
                 '--previous-supervisor-pid','99999999']
        return out,command

    @unittest.skipUnless(sys.platform == 'linux', 'Process adoption uses Linux /proc on the target server')
    def test_adopts_running_child_and_preserves_completed_job(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);out,command=self.fixture(root)
            s=json.loads((out/'matrix_status.json').read_text())
            first=s['runs'][0];d=out/'p0_11_101';d.mkdir();(d/'result.json').write_text('{"status":"completed"}')
            first.update(status='completed',directory=str(d))
            job=s['runs'][1];directory=out/'p1_11_101'
            child=subprocess.Popen([sys.executable,str(root/'dlkcat_adapter.py'),'--output-dir',str(directory),'--protocol','p1'])
            try:
                job.update(status='running',directory=str(directory),child_pid=child.pid)
                (out/'matrix_status.json').write_text(json.dumps(s))
                subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
            finally:child.wait(timeout=5)
            result=json.loads((out/'matrix_status.json').read_text())
            self.assertEqual(result['status'],'completed');self.assertEqual(result['completed_runs'],3)
            self.assertTrue(result['runs'][1]['adopted_by_parallel_supervisor'])
            self.assertEqual(result['runs'][1]['child_pid'],child.pid)
            self.assertEqual(len(list(out.glob('serial_status_before_parallel_*.json'))),1)

    def test_failure_halts_new_launches(self):
        with tempfile.TemporaryDirectory() as temp:
            out,command=self.fixture(Path(temp),fail=True)
            subprocess.run(command,check=True,capture_output=True,text=True,timeout=30)
            result=json.loads((out/'matrix_status.json').read_text())
            self.assertEqual(result['status'],'failed');self.assertEqual(result['failed_runs'],1)
            self.assertEqual([j['status'] for j in result['runs']],['failed','pending','pending'])
            self.assertFalse((out/'p1_11_101').exists())


if __name__=='__main__':unittest.main()
