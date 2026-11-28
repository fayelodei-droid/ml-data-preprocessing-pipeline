import numpy as np
from .validators import COLUMNS, validate_record


def process_dataset(data):
    cleaned_records, rejected_records = [], []
    for index, record in enumerate(data):
        try:
            cleaned_record = validate_record(record)
        except (ValueError, TypeError, KeyError, OverflowError) as error:
            rejected_records.append({'index': index, 'record': record,
                                     'error_type': type(error).__name__,
                                     'error_message': str(error)})
        else:
            cleaned_records.append(cleaned_record)
    return cleaned_records, rejected_records


def records_to_array(records):
    return np.array([[record[col] for col in COLUMNS] for record in records],
                    dtype=np.float64).reshape(-1, len(COLUMNS))
