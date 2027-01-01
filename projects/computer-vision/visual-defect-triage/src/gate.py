"""Where the model stops and policy starts.

Routing is a business rule, so it lives in its own module with its own tests,
separate from anything that touches a tensor.
"""
from src.config import settings
from src.schemas import DefectClass, Route

# Some defects never auto-accept whatever the confidence, because a structural
# failure reaching a customer is not comparable to a scratch reaching one.
NEVER_AUTO = frozenset({DefectClass.HAIRLINE_CRACK, DefectClass.WELD_VOID})


def route(predicted: DefectClass, p_good: float) -> Route:
    """p_good is the calibrated probability of PASS, not the top score.

    The top score of seven classes is never below 1/7, so a reject threshold
    of 0.02 on it can never fire. It also says how sure the model is without
    saying of what, so a part that is a scratch at 0.99 would be accepted.
    """
    if predicted in NEVER_AUTO:
        return Route.REVIEW
    if p_good >= settings.accept_above:
        return Route.AUTO_ACCEPT
    if p_good <= settings.reject_below:
        return Route.AUTO_REJECT
    return Route.REVIEW
