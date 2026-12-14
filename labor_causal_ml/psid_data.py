"""Load the 2,490 untreated DAAG::psid1 controls in the project schema."""
from datetime import datetime, timezone
from hashlib import sha256
import io
import json
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .data import FEATURES, ROOT

SOURCE = 'DAAG::psid1'
URL = ('https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/'
       'cc03c29690889dbe83089f5206e2422db8c3f71f/csv/DAAG/psid1.csv')
CHECKSUM = 'e66261aba97aec4bb67950efb4af49f9cd31444beeaab9a5c5150f69c19770f3'
DOCUMENTATION = 'https://vincentarelbundock.github.io/Rdatasets/doc/DAAG/psid1.html'
ORIGINAL = 'https://users.nber.org/~rdehejia/nswdata.html'


def parse_psid(payload):
    frame = pd.read_csv(io.BytesIO(payload)).rename(columns={'trt': 'treat', 'nodeg': 'nodegree'})
    columns = ['treat', *FEATURES, 're78']
    if not set(columns).issubset(frame):
        raise ValueError('PSID1 is missing required baseline or outcome columns')
    data = frame[columns].apply(pd.to_numeric, errors='raise')
    if len(data) != 2490 or not data.treat.eq(0).all():
        raise ValueError('Expected exactly 2,490 untreated PSID1 comparisons')
    if not np.isfinite(data.to_numpy()).all():
        raise ValueError('Nonfinite PSID1 observation')
    if not data[['black', 'hisp', 'marr', 'nodegree']].isin([0, 1]).all().all():
        raise ValueError('Invalid PSID1 binary indicator')
    return data


def load_psid():
    """Verify source bytes on every run. Preserve source order and duplicate rows."""
    path = ROOT / 'data/raw/psid1.csv'
    sidecar = path.with_suffix('.source.json')
    retrieved = None
    if path.exists():
        payload = path.read_bytes()
        if sidecar.exists():
            retrieved = json.loads(sidecar.read_text()).get('retrieved_at_utc')
    else:
        with urlopen(URL, timeout=30) as response:
            payload = response.read()
        retrieved = datetime.now(timezone.utc).isoformat()
    digest = sha256(payload).hexdigest()
    if digest != CHECKSUM:
        raise ValueError('PSID1 source checksum mismatch; verify the source before proceeding')
    frame = parse_psid(payload)
    metadata = {'source': SOURCE, 'url': URL, 'documentation_url': DOCUMENTATION,
                'original_study_data_page': ORIGINAL, 'sha256': digest, 'retrieved_at_utc': retrieved,
                'rows': len(frame), 'treated': int(frame.treat.sum()),
                'duplicate_numeric_rows_retained': int(frame.duplicated().sum()),
                'aliases': {'trt': 'treat', 'nodeg': 'nodegree'}}
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(payload)
    sidecar.write_text(json.dumps(metadata, indent=2)+'\n')
    return frame, metadata
