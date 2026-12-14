"""Client for Jev (TypeSafe Choice API). The API key comes from TYPESAFE_API_KEY and never enters traces."""
import asyncio
import json
import math
import os
import time
import urllib.error
import urllib.request


class JevHTTPError(RuntimeError):
    def __init__(self, status):
        self.status_code = status
        super().__init__(f'TypeSafe HTTP {status}')


class JevModel:
    endpoint = 'https://api.typesafe.ai/v1/systemone'

    def __init__(self, name: str, timeout: float = 120, retries: int = 2):
        self.name, self.timeout, self.retries = name, timeout, retries
        self._key = os.environ.get('TYPESAFE_API_KEY', '')
        if not self._key:
            raise ValueError('Set TYPESAFE_API_KEY in the environment')

    def _post(self, body):
        request = urllib.request.Request(
            self.endpoint, data=json.dumps(body, allow_nan=False).encode(),
            headers={'Authorization': 'Bearer ' + self._key, 'Content-Type': 'application/json'}, method='POST')
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            raise JevHTTPError(exc.code) from None

    async def choose(self, messages, instructions, criteria, trace, phase):
        """Ask Jev to pick one of `criteria` ({option_id: description}) given the conversation state."""
        if not 2 <= len(criteria) <= 255:
            raise ValueError('Jev Choice requires 2..255 options')
        body = {'model': self.name, 'state': {'messages': messages},
                'questions': {'answer': {'type': 'choice', 'instructions': instructions, 'criteria': criteria}}}
        started = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                result = await asyncio.to_thread(self._post, body)
                break
            except (JevHTTPError, urllib.error.URLError, TimeoutError) as exc:
                trace.event('jev_request_error', phase=phase, attempt=attempt + 1, error_type=type(exc).__name__,
                            status_code=getattr(exc, 'status_code', None))
                if (isinstance(exc, JevHTTPError) and exc.status_code not in {408, 429, 500, 502, 503, 504}) or attempt == self.retries:
                    raise
                await asyncio.sleep(min(30, 2 ** attempt))
        trace.event('jev_decision', phase=phase, request=body, response=result,
                    latency_ms=round((time.perf_counter() - started) * 1000, 3))
        answer = result['answers']['answer']
        probabilities = answer['probabilities']
        if answer.get('type') != 'choice' or answer.get('choice') not in criteria:
            raise ValueError('Invalid Jev choice response')
        if set(probabilities) != set(criteria) or any(
                isinstance(p, bool) or not isinstance(p, (int, float)) or not math.isfinite(p) or not 0 <= p <= 1
                for p in probabilities.values()):
            raise ValueError('Invalid Jev probability distribution')
        # Large option sets can sum to ~0.99; keep raw probabilities, reject only malformed mass.
        mass = math.fsum(probabilities.values())
        if not math.isclose(mass, 1, rel_tol=0, abs_tol=0.02):
            raise ValueError('Jev probabilities do not sum to one')
        if not math.isclose(mass, 1, rel_tol=0, abs_tol=1e-3):
            trace.event('jev_probability_mass', phase=phase, mass=mass, normalized=False)
        return answer
