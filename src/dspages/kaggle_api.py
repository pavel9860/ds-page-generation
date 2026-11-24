"""The Kaggle API client, authenticated (one place for every tool that pushes datasets or kernels).

The client's uploads (requests PUT) have no timeout: a connection that stalls after the last byte hangs the push for ever. Every request gets
a timeout here; a timed-out upload is resumed by the client."""

TIMEOUT = (30, 120)  # connect, read; the client retries an upload 10 times, so this is multiplied


def api():
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi

    if not getattr(requests.Session.request, "_timeout_set", False):
        send = requests.Session.request

        def request(self, *a, **kw):
            kw.setdefault("timeout", TIMEOUT)
            return send(self, *a, **kw)

        request._timeout_set = True
        requests.Session.request = request
    k = KaggleApi()
    k.authenticate()
    return k
