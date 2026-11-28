from .data_cleaning import process_dataset, records_to_array
from .preprocessing import preprocess_dataset, FEATURE_NAMES
from .reporting import generate_quality_report


def run_pipeline(raw_data, test_size=0.25, seed=42):
    cleaned, rejected = process_dataset(raw_data)
    result = preprocess_dataset(records_to_array(cleaned), test_size, seed)
    report = {'raw_validation': generate_quality_report(cleaned, rejected),
              'numpy_preprocessing': result['report'],
              'feature_names': list(FEATURE_NAMES), 'target': 'price',
              'final_valid_records': result['report']['valid_records'],
              'final_rejected_records': len(rejected) + len(result['rejected'])}
    result['raw_rejected'] = rejected
    result['report'] = report
    return result
