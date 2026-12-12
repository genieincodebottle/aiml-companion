"""Identity, encryption key, alert topic and the demo's own budget. Kept on `pause`."""
from __future__ import annotations

import aws_cdk as cdk
from aws_cdk import aws_budgets as budgets
from aws_cdk import aws_cognito as cognito
from aws_cdk import aws_kms as kms
from aws_cdk import aws_sns as sns
from aws_cdk import aws_sns_subscriptions as subs
from constructs import Construct

from ..config import Settings


class FoundationStack(cdk.Stack):
    def __init__(self, scope: Construct, id: str, *, settings: Settings, **kw) -> None:
        super().__init__(scope, id, **kw)
        s = settings

        self.key = kms.Key(
            self, "DataKey",
            alias=f"alias/{s.prefix}-demo-data",
            description="Encrypts the multi-agent demo's tables and documents",
            enable_key_rotation=True,
            removal_policy=cdk.RemovalPolicy.DESTROY,
            pending_window=cdk.Duration.days(7),
        )

        # Customers sign in here. The supervisor runtime trusts only tokens from this pool and client.
        self.user_pool = cognito.UserPool(
            self, "Users",
            user_pool_name=f"{s.prefix}-demo-users",
            self_sign_up_enabled=False,
            sign_in_aliases=cognito.SignInAliases(username=True),
            password_policy=cognito.PasswordPolicy(min_length=12, require_symbols=True, require_digits=True),
            account_recovery=cognito.AccountRecovery.NONE,
            removal_policy=cdk.RemovalPolicy.DESTROY,
        )
        self.client = self.user_pool.add_client(
            "ChatClient",
            user_pool_client_name=f"{s.prefix}-chat",
            generate_secret=False,
            auth_flows=cognito.AuthFlow(user_password=True, user_srp=True),
            access_token_validity=cdk.Duration.minutes(60),
            prevent_user_existence_errors=True,
        )

        self.alerts = sns.Topic(self, "Alerts", topic_name=f"{s.prefix}-demo-alerts", master_key=self.key)
        self.key.grant_encrypt_decrypt(cdk.aws_iam.ServicePrincipal("cloudwatch.amazonaws.com"))
        if s.alert_email:
            self.alerts.add_subscription(subs.EmailSubscription(s.alert_email))
            # Counts only resources tagged Project=mas-demo. Activate that cost allocation tag once (see RUNBOOK).
            budgets.CfnBudget(
                self, "DemoBudget",
                budget=budgets.CfnBudget.BudgetDataProperty(
                    budget_name=f"{s.prefix}-demo-monthly",
                    budget_type="COST",
                    time_unit="MONTHLY",
                    budget_limit=budgets.CfnBudget.SpendProperty(amount=s.monthly_budget_usd, unit="USD"),
                    cost_filters={"TagKeyValue": ["user:Project$mas-demo"]},
                ),
                notifications_with_subscribers=[
                    budgets.CfnBudget.NotificationWithSubscribersProperty(
                        notification=budgets.CfnBudget.NotificationProperty(
                            notification_type=kind, comparison_operator="GREATER_THAN", threshold=pct, threshold_type="PERCENTAGE"),
                        subscribers=[budgets.CfnBudget.SubscriberProperty(subscription_type="EMAIL", address=s.alert_email)],
                    )
                    for kind, pct in (("ACTUAL", 50), ("ACTUAL", 100), ("FORECASTED", 100))
                ],
            )

        cdk.CfnOutput(self, "Region", value=self.region)
        cdk.CfnOutput(self, "UserPoolId", value=self.user_pool.user_pool_id)
        cdk.CfnOutput(self, "UserPoolClientId", value=self.client.user_pool_client_id)
