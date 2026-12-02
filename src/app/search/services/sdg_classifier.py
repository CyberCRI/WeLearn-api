from src.app.search.infra.sdg_classifier import get_sdg_predictions
from src.app.shared.utils.dependencies import get_settings

# below this confidence the classifier's guess is noise
SDG_MIN_PREDICTION = 0.1
# the SDGs the search page shows for a query
MAX_QUERY_SDGS = 3


async def classify_sdgs(text: str) -> list[int]:
    """The SDGs `text` is about, most likely first; none when the classifier is off."""
    if not get_settings().SDG_CLASSIFIER_ENABLED:
        return []
    predictions = await get_sdg_predictions(text)
    likely = [p for p in predictions if p.prediction > SDG_MIN_PREDICTION]
    likely.sort(key=lambda p: p.prediction, reverse=True)
    return [p.sdg.code for p in likely[:MAX_QUERY_SDGS]]
