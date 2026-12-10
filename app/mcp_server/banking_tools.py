
import math

from mcp.server.fastmcp import FastMCP


mcp = FastMCP("Banking Tools")


@mcp.tool()
def calculate_mortgage_loan(
    annual_income: float,
    monthly_debts: float,
    annual_interest_rate: float,
    loan_term_years: int,
) -> dict:
    """
    Estimate monthly mortgage repayments using a simplified
    annuity calculation.

    This is an educational calculator, not a real lending decision.
    """

    numeric_values = {
        "annual_income": annual_income,
        "monthly_debts": monthly_debts,
        "annual_interest_rate": annual_interest_rate,
    }

    for field_name, value in numeric_values.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{field_name} must be a valid number.")

        if not math.isfinite(value):
            raise ValueError(f"{field_name} must be finite.")

    if annual_income <= 0 or annual_income > 100_000_000:
        raise ValueError(
            "Annual income must be greater than zero and no more than 100 million."
        )

    if monthly_debts < 0 or monthly_debts > 10_000_000:
        raise ValueError(
            "Monthly debts must be between zero and 10 million."
        )

    if annual_interest_rate < 0 or annual_interest_rate > 30:
        raise ValueError(
            "Interest rate must be between 0 and 30."
        )

    if isinstance(loan_term_years, bool) or not isinstance(
        loan_term_years, int
    ):
        raise ValueError("Loan term must be an integer.")

    if loan_term_years < 1 or loan_term_years > 40:
        raise ValueError(
            "Loan term must be between 1 and 40 years."
        )

    gross_monthly_income = annual_income / 12

    # Simplified training assumption, not a real lending rule.
    maximum_housing_payment = (
        gross_monthly_income * 0.30
    ) - monthly_debts

    if maximum_housing_payment <= 0:
        return {
            "status": "not_feasible",
            "message": (
                "Existing monthly debts exceed the assumed "
                "housing payment limit."
            ),
            "estimated_monthly_payment": 0,
            "estimated_loan_amount": 0,
            "disclaimer": (
                "This is an educational estimate, not a lending decision."
            ),
        }

    monthly_rate = annual_interest_rate / 100 / 12
    number_of_payments = loan_term_years * 12

    if monthly_rate == 0:
        estimated_loan_amount = (
            maximum_housing_payment * number_of_payments
        )
    else:
        estimated_loan_amount = (
            maximum_housing_payment
            * (1 - (1 + monthly_rate) ** -number_of_payments)
            / monthly_rate
        )

    return {
        "status": "estimate_only",
        "gross_monthly_income": round(gross_monthly_income, 2),
        "maximum_assumed_housing_payment": round(
            maximum_housing_payment, 2
        ),
        "estimated_monthly_payment": round(
            maximum_housing_payment, 2
        ),
        "estimated_loan_amount": round(
            estimated_loan_amount, 2
        ),
        "assumptions": [
            (
                "Housing payment is assumed to be 30% of gross "
                "monthly income minus monthly debts."
            ),
            (
                "Taxes, insurance, property costs and lender-specific "
                "affordability rules are excluded."
            ),
            "This calculation does not establish mortgage eligibility.",
        ],
        "disclaimer": (
            "Educational estimate only. Not a real lending decision "
            "or mortgage approval."
        ),
    }


@mcp.tool()
def get_mortgage_document_checklist(
    applicant_type: str,
) -> dict:
    """
    Return a fictional mortgage document checklist.

    These are training examples, not actual bank policy.
    """

    if not isinstance(applicant_type, str):
        raise ValueError("Applicant type must be a string.")

    normalized_type = applicant_type.strip().lower()

    checklists = {
        "employed": [
            "Identity document",
            "Recent salary slips",
            "Employer statement",
            "Recent bank statements",
        ],
        "self_employed": [
            "Identity document",
            "Recent annual financial statements",
            "Business registration details",
            "Recent tax returns",
            "Recent bank statements",
        ],
    }

    if normalized_type not in checklists:
        raise ValueError(
            "Applicant type must be 'employed' or 'self_employed'."
        )

    return {
        "applicant_type": normalized_type,
        "documents": checklists[normalized_type],
        "source": "Fictional training checklist",
        "disclaimer": (
            "This is not actual bank policy. Verify requirements "
            "against the applicable official lending policy."
        ),
    }


if __name__ == "__main__":
    mcp.run(transport="stdio")
