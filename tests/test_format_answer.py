from app.main import format_answer


def test_categorical_seniority_th():
    assert format_answer('seniority', '2', 'th') == 'ระดับกลาง'


def test_categorical_seniority_en():
    assert format_answer('seniority', '2', 'en') == 'Mid'


def test_salary_th():
    assert format_answer('salary_min', '30000', 'th') == '30,000 บาท'


def test_years_en():
    assert format_answer('min_years_exp', '1', 'en') == '1 year'
