"""Archive identity must be checked before reading sequence or route bytes."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

with patch.dict(os.environ, HWMON='.'):
    from live import VALUE_CACHES, cache_manifest, validate_cache


class CacheTest(unittest.TestCase):
    def test_legacy(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            validate_cache(root,'q4_0',128)
            for value in VALUE_CACHES[1:]:
                with self.assertRaises(ValueError):
                    validate_cache(root,value,128)

    def test_mismatches(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            for value in VALUE_CACHES:
                wanted=cache_manifest(value,65536)
                path=root/'cache.json'
                path.write_text(json.dumps(wanted))
                validate_cache(root,value,65536)
                for other in VALUE_CACHES:
                    if value!=other:
                        with self.assertRaises(ValueError):
                            validate_cache(root,other,65536)
                for key in wanted:
                    path.write_text(json.dumps(dict(wanted, **{key:'stale'})))
                    with self.assertRaises(ValueError):
                        validate_cache(root,value,65536)
