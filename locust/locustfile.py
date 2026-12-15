"""Locust load test for CreditWise FastAPI service."""

from locust import HttpUser, between, task

SAMPLE_APPLICANT = {
    "RevolvingUtilizationOfUnsecuredLines": 0.35,
    "age": 45,
    "NumberOfTime30-59DaysPastDueNotWorse": 0,
    "DebtRatio": 0.28,
    "MonthlyIncome": 6500.0,
    "NumberOfOpenCreditLinesAndLoans": 7,
    "NumberOfTimes90DaysLate": 0,
    "NumberRealEstateLoansOrLines": 1,
    "NumberOfTime60-89DaysPastDueNotWorse": 0,
    "NumberOfDependents": 1,
}


class CreditWiseUser(HttpUser):
    wait_time = between(0.1, 0.5)

    @task(4)
    def predict_single(self):
        self.client.post("/predict", json=SAMPLE_APPLICANT, name="/predict")

    @task(1)
    def health_check(self):
        self.client.get("/health", name="/health")
