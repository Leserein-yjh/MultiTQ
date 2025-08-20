import typing
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from MultiQA.ner_task import extract_time


def test_extract_time_annotation():
    hints = typing.get_type_hints(extract_time)
    assert hints["return"] == typing.List[str]


def test_extract_time_year():
    assert extract_time("The event happened in 1998.") == ["1998"]


def test_extract_time_month_year():
    assert extract_time("The event happened in March 2020.") == ["2020-03"]


def test_extract_time_full_date():
    assert extract_time("The event happened on March 5 2020.") == ["2020-03-05"]
