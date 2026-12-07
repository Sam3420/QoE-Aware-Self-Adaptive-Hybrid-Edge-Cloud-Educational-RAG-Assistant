"""Recommendations: too few usable videos widen the search; "find other videos" brings new ones; language filter."""
import httpx
import pytest

from agent.recommendations import STRATEGIES
from services.youtube.pipeline import RecommendationRequest
from services.youtube.ranking import title_in_other_script
from tests.youtube_fakes import OBJECTIVE, VIDEOS, FakeTranscripts, FakeYouTubeApi, api_error, make_pipeline, transcript

WIDE = dict(broader_searches=2, broader_page_size=15, require_transcript=True)


def request(**kw):
    base = dict(topic="photosynthesis class 10", objective=OBJECTIVE, concepts=["chlorophyll"], language_code="en",
                competency="beginner", competency_num=0.0)
    return RecommendationRequest(**{**base, **kw})


@pytest.fixture
def catalogue(monkeypatch):
    """40 videos on the objective; returns (id order, transcripts in which only `usable` positions have a track)."""
    ids = [f"catalogue{i:02d}" for i in range(40)]
    for vid in ids:
        monkeypatch.setitem(VIDEOS, vid, {"title": f"Photosynthesis chlorophyll light energy glucose {vid}",
                                          "desc": OBJECTIVE, "duration": "PT10M", "views": "1000", "likes": "10",
                                          "caption": "true", "lang": "en"})

    def tracks(usable):
        return FakeTranscripts(records={ids[i]: transcript(ids[i], [OBJECTIVE]) for i in usable}, failures={})
    return ids, tracks


def searches(api):
    return [r.url.params for r in api.requests if r.url.path.endswith("/search")]


def test_too_few_usable_videos_widen_the_search_until_there_are_five(catalogue):
    ids, tracks = catalogue
    api = FakeYouTubeApi(ids)
    result = make_pipeline(api, tracks([0, 1, 10, 11, 12]), **WIDE).run(request(), STRATEGIES["R1"])
    assert len(result.recommendations) == 5
    assert [r.rank for r in result.recommendations] == [1, 2, 3, 4, 5]
    assert len({r.video_id for r in result.recommendations}) == 5
    assert searches(api)[1]["q"] == "photosynthesis class 10"  # the wider search is the topic alone
    assert result.status == "ok" and result.extra["wider_new_searches"] == 1


def test_enough_usable_videos_cost_no_extra_search(catalogue):
    ids, tracks = catalogue
    api = FakeYouTubeApi(ids)
    result = make_pipeline(api, tracks(range(5)), **WIDE).run(request(), STRATEGIES["R1"])
    assert len(result.recommendations) == 5 and len(searches(api)) == 1


def test_at_most_two_extra_searches_and_fewer_than_five_is_reported_as_it_is(catalogue):
    ids, tracks = catalogue
    api = FakeYouTubeApi(ids)
    result = make_pipeline(api, tracks([0]), **WIDE).run(request(), STRATEGIES["R1"])
    assert len(searches(api)) == 3
    assert [r.video_id for r in result.recommendations] == [ids[0]] and result.status == "ok"


def test_without_widening_there_is_one_search(catalogue):
    ids, tracks = catalogue
    api = FakeYouTubeApi(ids)
    result = make_pipeline(api, tracks([0]), require_transcript=True).run(request(), STRATEGIES["R1"])
    assert len(searches(api)) == 1 and len(result.recommendations) == 1


def test_find_other_videos_searches_wider_and_never_repeats_a_shown_video(catalogue):
    ids, tracks = catalogue
    api = FakeYouTubeApi(ids)
    result = make_pipeline(api, tracks(range(10)), **WIDE).run(request(refresh=True, shown=ids[:3]), STRATEGIES["R1"])
    assert {s["q"] for s in searches(api)} == {"photosynthesis class 10"}
    offered = [r.video_id for r in result.recommendations]
    assert offered and not set(offered) & set(ids[:3])


def test_a_failed_wider_search_keeps_the_videos_already_found(catalogue):
    ids, tracks = catalogue

    class QuotaRunsOut(FakeYouTubeApi):
        def __call__(self, req: httpx.Request) -> httpx.Response:
            if req.url.path.endswith("/search") and searches(self):
                self.requests.append(req)
                return api_error(403, "quotaExceeded")(req)
            return super().__call__(req)

    result = make_pipeline(QuotaRunsOut(ids), tracks([0]), **WIDE).run(request(), STRATEGIES["R1"])
    assert len(result.recommendations) == 1 and result.status == "degraded"
    assert any("search failed" in e for e in result.errors)


def test_videos_in_another_language_are_removed(catalogue, monkeypatch):
    ids, tracks = catalogue
    VIDEOS[ids[0]]["lang"] = "hi"  # tagged Hindi
    VIDEOS[ids[1]]["title"] = "ಲೈಫ್ ಪ್ರೋಸೆಸ್ಸ್ಸ್ photosynthesis chlorophyll light energy glucose"  # tagged English
    VIDEOS[ids[2]]["lang"] = "zxx"  # "no linguistic content" names no language: not a mismatch
    result = make_pipeline(FakeYouTubeApi(ids[:4]), tracks(range(4)), require_language_match=True,
                           require_transcript=True).run(request(), STRATEGIES["R1"])
    assert {r.video_id for r in result.recommendations} == {ids[2], ids[3]}
    reasons = {f.video_id: f.reason for f in result.filtered}
    assert "language hi" in reasons[ids[0]] and "another script" in reasons[ids[1]]


@pytest.mark.parametrize("title, language, expected", [
    ("Life Processes in One Shot", "en", False),
    ("ಲೈಫ್ ಪ್ರೋಸೆಸ್ಸ್ಸ್ in One Shot", "en", True),
    ("जीवन प्रक्रियाएं Class 10", "en", True),
    ("जीवन प्रक्रियाएं Class 10", "hi", False),
    ("ಲೈಫ್ ಪ್ರೋಸೆಸ್ಸ್ಸ್ in One Shot", "hi", True),
    ("α-amylase and digestion", "en", False),  # one Greek letter is not a language
    ("ಲೈಫ್ ಪ್ರೋಸೆಸ್ಸ್ಸ್", "xx", False),  # unmapped language: cannot tell, never filters
])
def test_title_script(title, language, expected):
    assert title_in_other_script(title, language) is expected
