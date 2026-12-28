import json
import re

from src import settings as cfg
from src import tariff as trf

APP = cfg.PROJECT_ROOT / "app" / "driver_app.html"


def test_driver_app_embeds_the_current_tariff_card():
    html = APP.read_text()
    assert "__CARD_JSON__" not in html and "__BEHAVIOUR_QUANTILES__" not in html
    card = json.loads(re.search(r"const CARD = (\{.*?\});\n", html, re.S).group(1))
    assert card == trf.load_card()
    quantiles = json.loads(re.search(r"const BEHAVIOUR_Q = (\[.*?\]);\n", html, re.S).group(1))
    assert len(quantiles) == 101 and quantiles == sorted(quantiles)
