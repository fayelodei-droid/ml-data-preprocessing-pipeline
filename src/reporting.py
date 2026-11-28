def generate_quality_report(cleaned, rejected):
    total = len(cleaned) + len(rejected)
    counts = {}
    for record in rejected:
        name = record['error_type']
        counts[name] = counts.get(name, 0) + 1
    return {'total_records': total, 'valid_records': len(cleaned),
            'rejected_records': len(rejected),
            'validation_rate': round(len(cleaned) / total * 100, 2) if total else 0.0,
            'rejection_rate': round(len(rejected) / total * 100, 2) if total else 0.0,
            'error_distribution': counts}
