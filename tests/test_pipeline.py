import json
from pathlib import Path
import unittest
import numpy as np
from src.validators import validate_record, validate_rooms, validate_area
from src.data_cleaning import process_dataset, records_to_array
from src.preprocessing import clean_dataset, prepare_dataset
from src.pipeline import run_pipeline

ROOT = Path(__file__).resolve().parents[1]

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.raw = json.loads((ROOT / 'data/raw_dataset.json').read_text())

    def test_validation(self):
        self.assertEqual(validate_record(self.raw[0])['area'], 45)
        for value in (True, '2.5', 'nan', 0):
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_rooms(value)
        with self.assertRaises(ValueError):
            validate_area(True)

    def test_rejection_tracking(self):
        clean, rejected = process_dataset(self.raw)
        self.assertEqual((len(clean), len(rejected)), (6, 8))
        self.assertEqual(records_to_array(clean).shape, (6, 5))
        self.assertEqual(records_to_array([]).shape, (0, 5))
        self.assertEqual(rejected[0]['index'], 2)

    def test_numeric_masks(self):
        data = np.array([[45,2,3,10,90000], [np.nan,2,3,10,90000],
                         [45,2.5,3,10,90000], [45,2,3,10,np.inf]])
        clean, rejected = clean_dataset(data)
        self.assertEqual((len(clean), len(rejected)), (1, 3))

    def test_reproducibility_and_alignment(self):
        first, second = run_pipeline(self.raw), run_pipeline(self.raw)
        for key in ('X_train','X_test','y_train','y_test'):
            np.testing.assert_array_equal(first[key], second[key])
        self.assertEqual(first['X_train'].shape, (4, 3))
        self.assertEqual(first['X_test'].shape, (2, 3))
        mapping = {float(r['area']): float(r['price']) for r in process_dataset(self.raw)[0]}
        for x, y in zip(np.vstack((first['X_train'], first['X_test'])),
                        np.concatenate((first['y_train'], first['y_test']))):
            self.assertEqual(mapping[x[0]], y)
        self.assertEqual(first['report']['final_rejected_records'], 8)

    def test_bad_split(self):
        with self.assertRaises(ValueError):
            prepare_dataset(np.empty((0,5)))
        with self.assertRaises(ValueError):
            prepare_dataset(np.ones((4,5)), test_size=1)

if __name__ == '__main__':
    unittest.main()
