import json
import time
from email.utils import parsedate_to_datetime
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, Request, build_opener


class ApiError(RuntimeError):
    def __init__(self, message, status=None):
        super().__init__(message)
        self.status = status


class NoRedirects(HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def retry_delay(value):
    if value is not None:
        value = value.strip()
        if value.isascii() and value.isdigit() and len(value) <= 10:
            return int(value)
        try:
            return max(0, parsedate_to_datetime(value).timestamp() - time.time())
        except (ValueError, TypeError, OverflowError, OSError):
            pass
    return 1


def request_json(method, url, authorization, body=None, *, timeout=60, retry_429=False):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(url, data=data, method=method, headers={
        "Authorization": authorization,
        "Accept": "application/json",
        "Content-Type": "application/json",
    })
    opener = build_opener(NoRedirects())
    while True:
        try:
            with opener.open(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            with error:
                if error.code != 429 or not retry_429:
                    raise ApiError(f"{method} {url} returned HTTP {error.code}", error.code) from None
                delay = retry_delay(error.headers.get("Retry-After") if error.headers is not None else None)
        except (URLError, OSError, HTTPException, ValueError) as error:
            raise ApiError(f"{method} {url} failed ({type(error).__name__})") from None
        retry_429 = False
        time.sleep(delay)
