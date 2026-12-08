import json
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


def request_json(method, url, authorization, body=None, *, timeout=60):
    data = None if body is None else json.dumps(body).encode("utf-8")
    request = Request(url, data=data, method=method, headers={
        "Authorization": authorization,
        "Accept": "application/json",
        "Content-Type": "application/json",
    })
    try:
        with build_opener(NoRedirects()).open(request, timeout=timeout) as response:
            return json.load(response)
    except HTTPError as error:
        raise ApiError(f"{method} {url} returned HTTP {error.code}", error.code) from None
    except (URLError, OSError, HTTPException, ValueError) as error:
        raise ApiError(f"{method} {url} failed ({type(error).__name__})") from None
