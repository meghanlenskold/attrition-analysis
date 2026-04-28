import pandas as pd
import pytest
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)
from src.load_data import clean_employee_data


@pytest.fixture
def sample_df():
    """Six employees across three departments with known, predictable values.

    Leavers (Yes): employees 1, 3, 5 — overtime Yes, satisfaction 2, lower income.
    Stayers  (No): employees 2, 4, 6 — overtime No,  satisfaction 3, higher income.

    Expected results:
      attrition_rate              → 50.0%
      attrition_by_department     → each dept 50% (1 leaver out of 2)
      attrition_by_overtime       → Yes=100%, No=0%
      average_income_by_attrition → Yes=4500.0, No=7000.0
      satisfaction_summary        → sat2=100%, sat3=0%
    """
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "HR", "HR", "IT", "IT"],
            "age": [30, 35, 28, 42, 25, 38],
            "monthly_income": [4000, 6000, 5000, 7000, 4500, 8000],
            "job_satisfaction": [2, 3, 2, 3, 2, 3],
            "overtime": ["Yes", "No", "Yes", "No", "Yes", "No"],
            "travel_frequency": ["Frequent", "Rarely", "Occasional", "Rarely", "Frequent", "Rarely"],
            "years_at_company": [1, 5, 2, 10, 1, 8],
            "attrition": ["Yes", "No", "Yes", "No", "Yes", "No"],
        }
    )


# ---------------------------------------------------------------------------
# attrition_rate
# ---------------------------------------------------------------------------

def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_rate_empty_dataframe_returns_zero():
    df = pd.DataFrame(columns=["employee_id", "attrition"])
    assert attrition_rate(df) == 0.0


# ---------------------------------------------------------------------------
# attrition_by_department
# ---------------------------------------------------------------------------

def test_attrition_by_department_returns_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_computes_correct_rates(sample_df):
    result = attrition_by_department(sample_df)
    # Each department: 2 employees, 1 leaver → 50%
    assert (result["employees"] == 2).all()
    assert (result["leavers"] == 1).all()
    assert (result["attrition_rate"] == 50.0).all()


def test_attrition_by_department_sorted_descending(sample_df):
    result = attrition_by_department(sample_df)
    rates = result["attrition_rate"].tolist()
    assert rates == sorted(rates, reverse=True)


# ---------------------------------------------------------------------------
# attrition_by_overtime
# ---------------------------------------------------------------------------

def test_attrition_by_overtime_computes_correct_rates(sample_df):
    result = attrition_by_overtime(sample_df)
    yes_row = result[result["overtime"] == "Yes"].iloc[0]
    no_row = result[result["overtime"] == "No"].iloc[0]
    # All overtime-Yes employees left; none of the overtime-No employees did
    assert yes_row["attrition_rate"] == 100.0
    assert no_row["attrition_rate"] == 0.0
    assert yes_row["employees"] == 3
    assert no_row["employees"] == 3


# ---------------------------------------------------------------------------
# average_income_by_attrition
# ---------------------------------------------------------------------------

def test_average_income_by_attrition_computes_correct_means(sample_df):
    result = average_income_by_attrition(sample_df)
    # Leavers:  4000 + 5000 + 4500 = 13500 / 3 = 4500.0
    # Stayers:  6000 + 7000 + 8000 = 21000 / 3 = 7000.0
    yes_income = result[result["attrition"] == "Yes"]["avg_monthly_income"].iloc[0]
    no_income = result[result["attrition"] == "No"]["avg_monthly_income"].iloc[0]
    assert yes_income == 4500.0
    assert no_income == 7000.0


# ---------------------------------------------------------------------------
# satisfaction_summary
# ---------------------------------------------------------------------------

def test_satisfaction_summary_computes_per_group_rate(sample_df):
    result = satisfaction_summary(sample_df)
    # Satisfaction 2: 3 employees, 3 leavers → 100%
    # Satisfaction 3: 3 employees, 0 leavers → 0%
    sat2 = result[result["job_satisfaction"] == 2].iloc[0]
    sat3 = result[result["job_satisfaction"] == 3].iloc[0]
    assert sat2["attrition_rate"] == 100.0
    assert sat3["attrition_rate"] == 0.0


def test_satisfaction_summary_uses_group_not_total_leavers():
    # Regression test for the denominator bug:
    # sat1: 3 employees, 1 leaver → 33.33%  (old bug gave 50% — 1 out of 2 total leavers)
    # sat2: 1 employee,  1 leaver → 100%    (old bug gave 50%)
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [1, 1, 1, 2],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = satisfaction_summary(df)
    sat1 = result[result["job_satisfaction"] == 1].iloc[0]
    sat2 = result[result["job_satisfaction"] == 2].iloc[0]
    assert sat1["attrition_rate"] == round(1 / 3 * 100, 2)  # 33.33
    assert sat2["attrition_rate"] == 100.0


def test_satisfaction_summary_sorted_by_satisfaction():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "job_satisfaction": [3, 1, 4, 2],
            "attrition": ["No", "Yes", "No", "Yes"],
        }
    )
    result = satisfaction_summary(df)
    scores = result["job_satisfaction"].tolist()
    assert scores == sorted(scores)


# ---------------------------------------------------------------------------
# clean_employee_data
# ---------------------------------------------------------------------------

def test_clean_employee_data_raises_on_missing_column():
    df = pd.DataFrame({"employee_id": [1], "department": ["Sales"]})
    with pytest.raises(ValueError, match="Missing required columns"):
        clean_employee_data(df)


def test_clean_employee_data_fills_nulls():
    df = pd.DataFrame(
        {
            "employee_id": [1],
            "department": [None],
            "age": [30],
            "monthly_income": [5000],
            "job_satisfaction": [None],
            "overtime": [None],
            "travel_frequency": [None],
            "years_at_company": [5],
            "attrition": ["yes"],
        }
    )
    result = clean_employee_data(df)
    assert result["department"].iloc[0] == "Unknown"
    assert result["overtime"].iloc[0] == "No"
    assert result["travel_frequency"].iloc[0] == "Rarely"
    assert result["job_satisfaction"].iloc[0] == 3
    assert result["attrition"].iloc[0] == "Yes"  # title-cased from "yes"
