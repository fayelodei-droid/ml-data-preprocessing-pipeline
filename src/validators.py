import math

COLUMNS = ('area', 'rooms', 'floor', 'age', 'price')

def numeric(value):
    if isinstance(value, bool):
        raise ValueError('Boolean is not a numeric feature')
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Value must be finite')
    return number


def validate_area(value):
    area = numeric(value)
    if not 0 < area <= 500:
        raise ValueError('Area must be between 0 and 500')
    return area


def validate_integer(value, name, minimum, maximum):
    number = numeric(value)
    if not number.is_integer() or not minimum <= number <= maximum:
        raise ValueError(f'{name} must be an integer between {minimum} and {maximum}')
    return int(number)


def validate_rooms(value):
    return validate_integer(value, 'Rooms', 1, 20)


def validate_price(value):
    price = numeric(value)
    if not 0 < price <= 10_000_000:
        raise ValueError('Price must be between 0 and 10000000')
    return price


def validate_record(record):
    if not isinstance(record, dict):
        raise TypeError('Record must be a dict')
    return {
        'area': validate_area(record['area']),
        'rooms': validate_rooms(record['rooms']),
        'floor': validate_integer(record['floor'], 'Floor', 0, 200),
        'age': validate_integer(record['age'], 'Age', 0, 300),
        'price': validate_price(record['price'])
    }
