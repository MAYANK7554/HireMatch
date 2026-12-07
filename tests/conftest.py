import copy
import json
from types import SimpleNamespace

import pytest

from hirematch.config import Settings
from hirematch.data import load_jobs
from hirematch.embeddings import LSAEmbedder
from hirematch.extract import RuleExtractor
from hirematch.pipeline import Matcher


@pytest.fixture(scope="session")
def matcher() -> Matcher:
    return Matcher.build(load_jobs(), RuleExtractor(), LSAEmbedder())


class FakeChatClient:
    """Stands in for the OpenAI client. Returns scripted messages in order."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        # snapshot: the agent keeps appending to the same messages list afterwards
        self.calls.append(copy.deepcopy(kwargs))
        msg = self.replies.pop(0)
        if isinstance(msg, Exception):  # scripted API error
            raise msg
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeAPIError(Exception):
    """Looks like an openai.APIStatusError: has status_code and a JSON body."""

    def __init__(self, status_code, body, message=None):
        super().__init__(message or f"Error code: {status_code}")
        self.status_code = status_code
        self.body = body
        self.response = None


def text_msg(content):
    return SimpleNamespace(content=content, tool_calls=None)


def tool_msg(name, args, call_id="call_1"):
    call = SimpleNamespace(id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args)))
    return SimpleNamespace(content=None, tool_calls=[call])


@pytest.fixture
def fake_settings(tmp_path):
    return Settings(llm_api_key="x", llm_model="fake", cache_dir=tmp_path / "cache", index_dir=tmp_path / "index")
