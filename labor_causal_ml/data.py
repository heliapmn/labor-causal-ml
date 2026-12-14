"""Checksum-verified public source acquisition; raw files stay outside Git."""
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
from urllib.request import urlopen
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'nsw_mixtape': ('72efd333a4b94a2bee55149d3542021d0adde03201d010ebe971e3e863360cd6', 445, 185),
    'cps_mixtape': ('e357e728bfefa729ff880377aca072aa01563a4b412d956dcf70f2539446cdf5', 15992, 0),
}
FEATURES = ['age', 'educ', 'black', 'hisp', 'marr', 'nodegree', 're74', 're75']


def validate(frame, name):
    if name not in SOURCES:
        raise ValueError('Unknown source')
    columns = ['treat', *FEATURES, 're78']
    if not set(columns).issubset(frame.columns):
        raise ValueError('Required data columns missing')
    data = frame[columns].apply(pd.to_numeric, errors='raise')
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError('Missing or nonfinite observations')
    if not data[['treat', 'black', 'hisp', 'marr', 'nodegree']].isin([0, 1]).all().all():
        raise ValueError('Invalid binary indicator')
    _, expected_n, treated = SOURCES[name]
    if len(data) != expected_n or int(data.treat.sum()) != treated:
        raise ValueError('Unexpected source sample counts')
    # Identical feature/outcome rows may describe different individuals: retain them.
    return data


def load_source(name):
    expected, _, _ = SOURCES[name]
    url = f'https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/causaldata/{name}.csv'
    path = ROOT/'data/raw'/f'{name}.csv'
    meta_path = path.with_suffix('.source.json')
    fetched = None
    if path.exists():
        payload = path.read_bytes()
        if meta_path.exists():
            fetched = json.loads(meta_path.read_text()).get('retrieved_at_utc')
    else:
        with urlopen(url, timeout=30) as response:
            payload = response.read()
        fetched = datetime.now(timezone.utc).isoformat()
    digest = hashlib.sha256(payload).hexdigest()
    if digest != expected:
        raise ValueError(f'{name}: source checksum changed; review before proceeding')
    frame = validate(pd.read_csv(io.BytesIO(payload)), name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    metadata = {'source': name, 'url': url, 'sha256': digest, 'retrieved_at_utc': fetched,
                'rows': len(frame), 'treated': int(frame.treat.sum()),
                'duplicate_numeric_rows_retained': int(frame.duplicated().sum())}
    meta_path.write_text(json.dumps(metadata, indent=2)+'\n')
    return frame, metadata
