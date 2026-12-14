import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path

from labor_causal_ml.psid_data import load_psid, parse_psid


class PsidDataTests(unittest.TestCase):
    header = 'rownames,trt,age,educ,black,hisp,marr,nodeg,re74,re75,re78\n'

    def payload(self, size, treatment=0):
        rows = [f'{i+1},{treatment},28,12,0,1,1,0,2300,1900,4500\n' for i in range(size)]
        return (self.header + ''.join(rows)).encode()

    def test_rejects_smaller_lalonde_comparison_sample(self):
        for size in (253, 128):
            with self.subTest(size=size), self.assertRaisesRegex(ValueError, '2,490 untreated'):
                parse_psid(self.payload(size))

    def test_refuses_a_treated_group(self):
        with self.assertRaisesRegex(ValueError, '2,490 untreated'):
            parse_psid(self.payload(2490, treatment=1))

    def test_rejects_edited_cache_even_with_valid_schema_and_counts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root/'data/raw/psid1.csv'
            path.parent.mkdir(parents=True)
            path.write_bytes(self.payload(2490))
            with patch('labor_causal_ml.psid_data.ROOT', root):
                with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                    load_psid()


if __name__ == '__main__':
    unittest.main()
