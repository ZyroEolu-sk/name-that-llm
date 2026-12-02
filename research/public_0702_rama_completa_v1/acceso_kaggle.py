import os
from datetime import datetime, timedelta, timezone

from kagglesdk.kaggle_client import KaggleClient
from kagglesdk.kaggle_creds import KaggleCredentials


def autenticar():
    with KaggleClient() as client:
        credenciales = KaggleCredentials.load(client)
        if not credenciales._access_token_expiration or credenciales._access_token_expiration < datetime.now(timezone.utc) + timedelta(minutes=5):
            credenciales.refresh_access_token()
        os.environ['KAGGLE_API_TOKEN'] = credenciales.get_access_token()
        os.environ['KAGGLE_USERNAME'] = credenciales.get_username()
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    return api
