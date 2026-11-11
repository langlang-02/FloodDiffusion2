"""Replay persisted W&B history by stable row offsets; follow a live run.

Run as the experiment owner. Uses that user's netrc and proxy environment.
Does not change training code, checkpoints, RNG, or the local event stream.
"""
import argparse
import fcntl
import json
import netrc
import os
from pathlib import Path
import time
import requests
from wandb.proto.wandb_internal_pb2 import Record
from wandb.sdk.internal.datastore import DataStore


def decode_items(items):
    row = {}
    for item in items:
        keys = list(item.nested_key) or [item.key]
        target = row
        for key in keys[:-1]:
            target = target.setdefault(key, {})
        target[keys[-1]] = json.loads(item.value_json)
    return row


def read_history(path):
    store = DataStore()
    store.open_for_scan(str(path))
    rows, summary = [], {}
    try:
        while True:
            try:
                data = store.scan_data()
            except AssertionError:
                if store.in_last_block():
                    break  # writer may have only written part of the final record
                raise
            if data is None:
                break
            record = Record()
            record.ParseFromString(data)
            if record.HasField('history'):
                row = decode_items(record.history.item)
                rows.append(row)
                summary.update(row)
    finally:
        store._fp.close()
    return rows, summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--training-pid', type=int, required=True)
    parser.add_argument('--watch-native', action='store_true', help='Wait for a fatal native uploader error before taking over')
    args = parser.parse_args()
    lock = (args.run_dir / 'history_recovery.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.watch_native:
        debug = args.run_dir / 'wandb/latest-run/logs/debug-internal.log'
        while Path(f'/proc/{args.training_pid}').exists():
            if debug.exists():
                with debug.open('rb') as stream:
                    stream.seek(max(0, debug.stat().st_size - 131072))
                    tail = stream.read().decode(errors='replace')
                if 'filestream: fatal error' in tail:
                    print('Native uploader failed; taking over persisted history',flush=True)
                    break
            time.sleep(30)
        else:
            return
    metadata = json.loads((args.run_dir / 'wandb_run.json').read_text())
    host = 'api.forge.coreweave.com'
    credentials = netrc.netrc().authenticators(host)
    session = requests.Session()
    session.auth = (credentials[0], credentials[2])
    url = f"https://{host}/files/{metadata['entity']}/{metadata['project']}/{metadata['id']}/file_stream"
    event_path = args.run_dir / 'wandb/latest-run' / f"run-{metadata['id']}.wandb"
    sent = 0
    while True:
        try:
            rows, summary = read_history(event_path)
            if len(rows) < sent:
                raise RuntimeError('Local history shrank; refusing offset mismatch')
            for offset in range(sent, len(rows), 250):
                batch = rows[offset:offset + 250]
                response = session.post(url, json={'files': {'wandb-history.jsonl': {
                    'offset': offset, 'content': [json.dumps(row, allow_nan=False) for row in batch]}}}, timeout=30)
                response.raise_for_status()
                sent = offset + len(batch)
            response = session.post(url, json={'files': {'wandb-summary.json': {
                'offset': 0, 'content': [json.dumps(summary, allow_nan=False)]}}}, timeout=30)
            response.raise_for_status()
            state = dict(time=time.time(), rows=sent, step=summary.get('step'), status='synced')
            (args.run_dir / 'history_recovery_status.json').write_text(json.dumps(state)+'\n')
            print(json.dumps(state), flush=True)
            if not Path(f'/proc/{args.training_pid}').exists():
                status = json.loads((args.run_dir / 'status.json').read_text())
                complete = status.get('epoch', 0) >= 100
                response = session.post(url, json={'complete': True, 'exitcode': 0 if complete else 1}, timeout=30)
                response.raise_for_status()
                break
        except (requests.RequestException, OSError) as error:
            print(json.dumps({'time':time.time(),'error':str(error)}),flush=True)
        time.sleep(30)


if __name__ == '__main__':
    main()
