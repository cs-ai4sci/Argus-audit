"""Continue an existing verified CUDA matrix with bounded parallel workers.

Preserves every adapter/config/split and adopts in-flight jobs without restarting.
Only use after stopping the previous supervisor (not its training child).
"""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from run_cuda_matrix import atomic_json, sha, verify_result


def process_matches(pid, directory):
    try:
        command = Path(f'/proc/{pid}/cmdline').read_bytes().split(b'\0')
        return b'--output-dir' in command and str(directory).encode() in command
    except FileNotFoundError:
        return False


def worker_count(path, default):
    value = json.loads(path.read_text())['workers'] if path.exists() else default
    if type(value) is not int or not 1 <= value <= 8:
        raise ValueError('workers must be an integer in [1, 8]')
    return value


def next_pending(jobs, control):
    settings = json.loads(control.read_text())
    priority = settings.get('priority_runs', [])
    if not isinstance(priority, list) or any(not isinstance(x, str) for x in priority) or len(set(priority)) != len(priority):
        raise ValueError('priority_runs must contain unique run names')
    ranks = {key: i for i, key in enumerate(priority)}
    allowed = selected_runs(jobs, settings)
    pending = [job for job in jobs if job['status'] == 'pending' and (allowed is None or run_name(job) in allowed)]
    return min(pending, key=lambda j: ranks.get(f"{j['protocol']}_{j['split_seed']}_{j['training_seed']}", len(ranks))) if pending else None


def run_name(job):
    return f"{job['protocol']}_{job['split_seed']}_{job['training_seed']}"


def selected_runs(jobs, settings):
    allowed = settings.get('selected_runs')
    if allowed is None:
        return None
    if not isinstance(allowed, list) or not allowed or any(not isinstance(x, str) for x in allowed) or len(set(allowed)) != len(allowed):
        raise ValueError('selected_runs must be a nonempty list of unique run names')
    if set(allowed) - {run_name(job) for job in jobs}:
        raise ValueError('Unknown selected run')
    return set(allowed)


def validate_jobs(status, config):
    if sha(config) != status['config_sha256']:
        raise ValueError('Original configuration changed')
    keys = [(j['protocol'], j['split_seed'], j['training_seed']) for j in status['runs']]
    if len(keys) != len(set(keys)) or len(keys) != status['total_runs']:
        raise ValueError('Duplicate or incomplete job plan')
    checked = set()
    for job in status['runs']:
        entry = job['entry']
        key = (entry['file'], entry['sha256'])
        if key not in checked and sha(entry['file']) != entry['sha256']:
            raise ValueError('Split changed')
        checked.add(key)
        if job['status'] not in ['pending', 'running', 'completed', 'failed']:
            raise ValueError('Unsupported job state')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--prepared-dir', required=True)
    parser.add_argument('--config', required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--previous-supervisor-pid', type=int, required=True)
    args = parser.parse_args()
    output = Path(args.output_dir).resolve()
    lock = (output/'parallel_supervisor.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    # The old supervisor must not be able to launch another child or write state.
    old = Path(f'/proc/{args.previous_supervisor_pid}/status')
    if old.exists():
        state_line = next(x for x in old.read_text().splitlines() if x.startswith('State:'))
        if 'T' not in state_line.split()[1]:
            raise ValueError('Previous supervisor must be stopped before handoff')
    status = json.loads((output/'matrix_status.json').read_text())
    original = copy.deepcopy(status)
    config = Path(args.config).resolve()
    settings = json.loads(config.read_text())
    if settings['device'] != 'cuda':
        raise ValueError('Explicit CUDA required')
    validate_jobs(status, config)
    control = output/'parallel_control.json'
    if not control.exists():
        atomic_json(control, {'workers': args.workers})
    worker_count(control, args.workers)
    selected_runs(status['runs'], json.loads(control.read_text()))
    active = {}
    for job in status['runs']:
        if job['status'] == 'completed':
            job['verification'] = verify_result(job['directory'], job['entry'], job['training_seed'], settings['epochs'])
        elif job['status'] == 'running':
            if not process_matches(job['child_pid'], job['directory']):
                raise ValueError('In-flight child does not match recorded output directory')
            active[job['child_pid']] = (job, None)
            job['adopted_by_parallel_supervisor'] = True
    snapshot = output/f'serial_status_before_parallel_{int(time.time())}.json'
    atomic_json(snapshot, original)
    status.update(pid=os.getpid(), previous_supervisor_pid=args.previous_supervisor_pid,
                  execution='bounded parallel CUDA children; same adapter, config, seeds and splits',
                  parallel_started_at_unix=time.time(), status='running',
                  scheduler_source_sha256=sha(__file__))
    failure = any(j['status'] == 'failed' for j in status['runs'])
    try:
        while True:
            if sha(config) != status['config_sha256']:
                raise ValueError('Original configuration changed')
            for pid, (job, child) in list(active.items()):
                code = child.poll() if child else (None if process_matches(pid, job['directory']) else 0)
                if code is None:
                    continue
                try:
                    if code:
                        raise RuntimeError(f'Training child exited {code}')
                    job['verification'] = verify_result(job['directory'], job['entry'], job['training_seed'], settings['epochs'])
                    job.update(status='completed', ended_at_unix=time.time(), exit_code=code)
                except Exception:
                    job.update(status='failed', ended_at_unix=time.time(), failure=traceback.format_exc())
                    with (output/'parallel_failures.log').open('a') as stream:
                        stream.write(job['failure']+'\n')
                    failure = True
                del active[pid]
            limit = worker_count(control, args.workers)
            while not failure and len(active) < limit:
                job = next_pending(status['runs'], control)
                if job is None:
                    break
                if sha(job['entry']['file']) != job['entry']['sha256']:
                    raise ValueError('Split changed before launch')
                key = f"{job['protocol']}_{job['split_seed']}_{job['training_seed']}"
                directory = output/key
                if directory.exists():
                    raise FileExistsError(f'Refusing to overwrite {directory}')
                command = [sys.executable, '-u', str(Path(__file__).parent/'dlkcat_adapter.py'),
                           '--prepared-dir', str(Path(args.prepared_dir).resolve()),
                           '--output-dir', str(directory), '--protocol', job['protocol'],
                           '--split-seed', str(job['split_seed']), '--training-seed', str(job['training_seed']),
                           '--config', str(config)]
                with (output/f'{key}_execution.log').open('x') as stream:
                    child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT)
                job.update(status='running', directory=str(directory), child_pid=child.pid,
                           started_at_unix=time.time(), parallel_launched=True)
                active[child.pid] = (job, child)
                # Persist after each launch to make a handoff recoverable.
                atomic_json(output/'matrix_status.json', status)
            status.update(completed_runs=sum(j['status']=='completed' for j in status['runs']),
                          failed_runs=sum(j['status']=='failed' for j in status['runs']),
                          active_runs=[Path(j['directory']).name for j, _ in active.values()],
                          active_run=None, workers=limit, updated_at_unix=time.time())
            allowed = selected_runs(status['runs'], json.loads(control.read_text()))
            if allowed is not None:
                selected = [j for j in status['runs'] if run_name(j) in allowed]
                status['selected_plan'] = {
                    'total_runs': len(selected),
                    'completed_runs': sum(j['status']=='completed' for j in selected),
                    'running_runs': sum(j['status']=='running' for j in selected),
                    'pending_runs': sum(j['status']=='pending' for j in selected),
                    'failed_runs': sum(j['status']=='failed' for j in selected),
                    'supplementary_completed_runs': sum(j['status']=='completed' and run_name(j) not in allowed for j in status['runs']),
                    'supplementary_running_runs': sum(j['status']=='running' and run_name(j) not in allowed for j in status['runs']),
                    'excluded_pending_runs': sum(j['status']=='pending' and run_name(j) not in allowed for j in status['runs']),
                    'run_names': sorted(allowed),
                }
            if not active:
                final_status = 'completed_selected_plan' if allowed is not None else 'completed'
                status.update(status='failed' if failure else final_status, ended_at_unix=time.time())
            else:
                status['status'] = 'draining_after_failure' if failure else 'running'
            atomic_json(output/'matrix_status.json', status)
            if not active:
                break
            time.sleep(5)
    except Exception:
        status.update(status='supervisor_failed_children_preserved', supervisor_failure=traceback.format_exc(),
                      updated_at_unix=time.time())
        atomic_json(output/'matrix_status.json', status)
        raise


if __name__ == '__main__':
    main()
