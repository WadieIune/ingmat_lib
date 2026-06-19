from src.cib_frdy_ingmatlib import mylibrary

def test_add_numbers():
    # Amsterdam to Berlin
    assert mylibrary.add_numbers(1, 2) == 3
    assert mylibrary.add_numbers(1.1, 2.1) == 3.2
    assert mylibrary.add_numbers(0, 0) == 0
