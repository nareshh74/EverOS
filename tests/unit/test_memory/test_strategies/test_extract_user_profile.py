"""Tests for :func:`extract_user_profile` (cluster path).

The strategy reads the profile and clusters from their stores, resolves
memcells through the episode index and the memcell store, and runs
``ProfileExtractor`` (patched). In-memory doubles from :mod:`tests.fakes`
stand in for every port, so the assertions are on what was stored.
"""

from __future__ import annotations

import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock, patch

import pytest
from everalgo.types import ChatMessage, MemCell
from everalgo.types import Profile as AlgoProfile

from everos.memory._partition_locks import _reset_for_tests
from everos.memory.deps import MemoryDeps
from everos.memory.events import ProfileClusterUpdated
from everos.memory.models import Cluster, Episode, Profile
from everos.memory.ports import MemoryRef, Scope, Stored
from everos.memory.strategies import EXTRACT_USER_PROFILE_SPEC, extract_user_profile
from tests.fakes import make_deps

_EXTRACTOR = "everos.memory.strategies.extract_user_profile.ProfileExtractor"


@pytest.fixture(autouse=True)
def _isolate_partition_locks() -> None:
    _reset_for_tests()


def _scope(owner_id: str = "u_alice") -> Scope:
    return Scope(
        app_id="default", project_id="default", owner_id=owner_id, owner_type="user"
    )


def _event(
    *,
    owner_id: str = "u_alice",
    memcell_id: str = "mc_aaaaaaaaaaa1",
    cluster_id: str = "cl_user00000001",
    language: str | None = None,
) -> ProfileClusterUpdated:
    return ProfileClusterUpdated(
        memcell_id=memcell_id,
        cluster_id=cluster_id,
        owner_id=owner_id,
        language=language,
    )


def _cluster(*, cluster_id: str, members: list[str], last_ts: int) -> Cluster:
    return Cluster(
        id=cluster_id,
        centroid=(0.0,) * 8,
        count=len(members),
        last_ts=last_ts,
        members=members,
    )


def _indexed_episode(scope: Scope, entry_id: str, memcell_id: str) -> Stored[Episode]:
    return Stored(
        ref=MemoryRef(
            id=f"{scope.owner_id}_{entry_id}", entry_id=entry_id, md_path="ep.md"
        ),
        scope=scope,
        item=Episode(
            owner_id=scope.owner_id,
            episode="...",
            summary="",
            timestamp=1_700_000_000_000,
            parent_id=memcell_id,
            parent_type="memcell",
        ),
    )


def _memcell(memcell_id: str, *, sender_id: str, ts_ms: int) -> MemCell:
    return MemCell(
        items=[
            ChatMessage(
                id=f"{memcell_id}_m1",
                role="user",
                content=f"hi from {sender_id}",
                timestamp=ts_ms,
                sender_id=sender_id,
            ),
        ],
        timestamp=ts_ms,
    )


def _seed(
    deps: MemoryDeps,
    scope: Scope,
    *,
    cluster_id: str,
    entry_id: str,
    memcell_id: str,
    last_ts: int,
) -> None:
    """One cluster → one indexed episode → one stored memcell."""
    deps.stores.cluster.seed(
        scope,
        "user_memory",
        _cluster(cluster_id=cluster_id, members=[entry_id], last_ts=last_ts),
    )
    deps.indexes.episode.seed(_indexed_episode(scope, entry_id, memcell_id))
    deps.stores.memcell.seed(
        memcell_id, _memcell(memcell_id, sender_id=scope.owner_id, ts_ms=last_ts)
    )


def test_spec() -> None:
    spec = EXTRACT_USER_PROFILE_SPEC
    assert spec.name == "extract_user_profile"
    assert ProfileClusterUpdated in spec.trigger.on
    assert spec.emits == frozenset()
    assert spec.max_retries == 2


async def test_init_mode_writes_profile_when_no_existing() -> None:
    """No prior profile → ProfileExtractor invoked without ``old_profile``."""
    deps = make_deps()
    _seed(
        deps,
        _scope(),
        cluster_id="cl_user00000001",
        entry_id="ep_20260101_0001",
        memcell_id="mc_aaaaaaaaaaa1",
        last_ts=1_700_000_001_000,
    )
    new_profile = AlgoProfile.model_validate(
        {
            "owner_id": "u_alice",
            "summary": "Alice is a hiker.",
            "timestamp": 1_700_000_001_000,
            "explicit_info": [{"description": "lives in tokyo"}],
            "implicit_traits": [{"description": "adventurous"}],
        }
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=new_profile)
        events = await extract_user_profile(_event(), deps)

    assert events == []
    # INIT mode — old_profile is None.
    extractor_call = extractor_cls.return_value.aextract.call_args
    assert extractor_call.kwargs["old_profile"] is None
    assert extractor_call.kwargs["sender_id"] == "u_alice"
    assert [mc.timestamp for mc in extractor_call.args[0]] == [1_700_000_001_000]

    # The freshly extracted profile is stored under the owner's scope.
    stored = deps.stores.profile.profiles[_scope()]
    assert stored.summary == "Alice is a hiker."
    assert stored.timestamp == 1_700_000_001_000
    assert [i.description for i in stored.explicit_info] == ["lives in tokyo"]
    assert [i.description for i in stored.implicit_traits] == ["adventurous"]


async def test_update_mode_rehydrates_old_profile() -> None:
    """Existing profile → algo Profile rehydrated and passed as old_profile."""
    deps = make_deps()
    _seed(
        deps,
        _scope(),
        cluster_id="cl_user00000001",
        entry_id="ep_20260101_0001",
        memcell_id="mc_aaaaaaaaaaa1",
        last_ts=1_700_000_002_000,
    )
    deps.stores.profile.profiles[_scope()] = Profile(
        owner_id="u_alice",
        summary="prior summary",
        timestamp=1_700_000_000_000,
        explicit_info=["prior fact"],
        implicit_traits=["prior trait"],
    )
    new_profile = AlgoProfile.model_validate(
        {
            "owner_id": "u_alice",
            "summary": "updated summary",
            "timestamp": 1_700_000_002_000,
            "explicit_info": [
                {"description": "prior fact"},
                {"description": "new fact"},
            ],
            "implicit_traits": [{"description": "prior trait"}],
        }
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=new_profile)
        await extract_user_profile(_event(), deps)

    # UPDATE mode — old_profile is the rehydrated algo type carrying prior fields.
    old = extractor_cls.return_value.aextract.call_args.kwargs["old_profile"]
    assert isinstance(old, AlgoProfile)
    assert old.summary == "prior summary"
    assert old.timestamp == 1_700_000_000_000
    assert [i.description for i in old.explicit_info] == ["prior fact"]
    assert deps.stores.profile.profiles[_scope()].summary == "updated summary"


# ── primary language (frozen once known) ─────────────────────────────────


@pytest.mark.parametrize(
    ("stored", "event_language", "expected"),
    [
        pytest.param(None, "Chinese", "Chinese", id="no-profile-init-freezes"),
        pytest.param("English", "Chinese", "English", id="frozen-wins-unchanged"),
        pytest.param("", "Chinese", "Chinese", id="unfrozen-takes-event"),
        pytest.param("", None, None, id="unknown-stays-unknown"),
    ],
)
async def test_profile_language_is_frozen_once_known(
    stored: str | None, event_language: str | None, expected: str | None
) -> None:
    """``stored``: ``None`` = no profile yet, ``""`` = one with no language."""
    deps = make_deps()
    _seed(
        deps,
        _scope(),
        cluster_id="cl_user00000001",
        entry_id="ep_20260101_0001",
        memcell_id="mc_aaaaaaaaaaa1",
        last_ts=1_700_000_002_000,
    )
    if stored is not None:
        deps.stores.profile.profiles[_scope()] = Profile(
            owner_id="u_alice",
            summary="prior",
            timestamp=1_700_000_000_000,
            primary_language=stored or None,
        )
    new_profile = AlgoProfile.model_validate(
        {"owner_id": "u_alice", "summary": "next", "timestamp": 1_700_000_002_000}
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=new_profile)
        await extract_user_profile(_event(language=event_language), deps)

    call = extractor_cls.return_value.aextract.call_args
    assert call.kwargs["output_language"] == expected
    assert deps.stores.profile.profiles[_scope()].primary_language == expected


async def test_primary_language_does_not_reach_the_algo_profile() -> None:
    """The frozen language is passed as ``output_language``, not as profile data."""
    deps = make_deps()
    _seed(
        deps,
        _scope(),
        cluster_id="cl_user00000001",
        entry_id="ep_20260101_0001",
        memcell_id="mc_aaaaaaaaaaa1",
        last_ts=1_700_000_002_000,
    )
    deps.stores.profile.profiles[_scope()] = Profile(
        owner_id="u_alice",
        summary="prior",
        timestamp=1_700_000_000_000,
        primary_language="English",
    )
    new_profile = AlgoProfile.model_validate(
        {"owner_id": "u_alice", "summary": "next", "timestamp": 1_700_000_002_000}
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=new_profile)
        await extract_user_profile(_event(), deps)

    old = extractor_cls.return_value.aextract.call_args.kwargs["old_profile"]
    assert "primary_language" not in old.model_dump()


async def test_skips_when_no_members() -> None:
    """An empty target cluster set (no fresh clusters) → no extractor call."""
    # Existing profile timestamp newer than every cluster's last_ts → no
    # target_cluster matches `last_ts > last_profile_ts`, and the current
    # cluster_id names a cluster that does not exist, so nothing is selected.
    deps = make_deps()
    deps.stores.cluster.seed(
        _scope(),
        "user_memory",
        _cluster(
            cluster_id="cl_other000001",
            members=["ep_other00000"],
            last_ts=1_600_000_000_000,
        ),
    )
    deps.stores.profile.profiles[_scope()] = Profile(
        owner_id="u_alice", summary="prior", timestamp=1_900_000_000_000
    )
    with patch(_EXTRACTOR) as extractor_cls:
        await extract_user_profile(_event(cluster_id="cl_unknown00000"), deps)

    extractor_cls.assert_not_called()
    assert deps.stores.profile.writes == []


# ── partition lock (owner_id-level serialisation) ────────────────────────


async def _run_serialisation_probe(owner_a: str, owner_b: str) -> list[str]:
    """Drive two extract_user_profile runs and record entry/exit order."""
    log: list[str] = []

    async def slow_aextract(_memcells, *, sender_id, **_kwargs):
        log.append(f"enter:{sender_id}")
        await asyncio.sleep(0.01)
        log.append(f"leave:{sender_id}")
        return AlgoProfile(
            owner_id=sender_id,
            summary="summary",
            timestamp=1_700_000_000_000,
            explicit_info=[],
            implicit_traits=[],
        )

    deps = make_deps()
    for owner, tag in ((owner_a, "a"), (owner_b, "b")):
        _seed(
            deps,
            _scope(owner),
            cluster_id=f"cl_{tag}",
            entry_id=f"ep_{tag}",
            memcell_id=f"mc_{tag}",
            last_ts=1_700_000_000_000,
        )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = slow_aextract
        await asyncio.gather(
            extract_user_profile(_event(owner_id=owner_a, cluster_id="cl_a"), deps),
            extract_user_profile(_event(owner_id=owner_b, cluster_id="cl_b"), deps),
        )
    return log


async def test_partition_lock_serialises_runs_on_same_owner() -> None:
    """Two runs sharing ``owner_id`` must not overlap critical sections."""
    log = await _run_serialisation_probe("u_alice", "u_alice")
    assert log == ["enter:u_alice", "leave:u_alice", "enter:u_alice", "leave:u_alice"]


async def test_partition_lock_lets_different_owners_run_in_parallel() -> None:
    """Runs on distinct ``owner_id`` must overlap (no false serialisation)."""
    log = await _run_serialisation_probe("u_alice", "u_bob")
    assert log.index("enter:u_alice") < log.index("leave:u_bob")
    assert log.index("enter:u_bob") < log.index("leave:u_alice")


@pytest.mark.parametrize("field", ["app_id", "project_id"])
async def test_partition_lock_keeps_same_owner_in_different_spaces_independent(
    field: str,
) -> None:
    entered = 0
    both_entered = asyncio.Event()

    async def extract(_memcells, *, sender_id, **_kwargs):
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await both_entered.wait()
        return AlgoProfile(
            owner_id=sender_id,
            summary="summary",
            timestamp=1_700_000_000_000,
            explicit_info=[],
            implicit_traits=[],
        )

    deps = make_deps()
    scopes = [_scope(), replace(_scope(), **{field: "other"})]
    events = []
    for i, scope in enumerate(scopes):
        cluster = f"cl_{i}"
        _seed(
            deps,
            scope,
            cluster_id=cluster,
            entry_id=f"ep_{i}",
            memcell_id=f"mc_{i}",
            last_ts=1_700_000_000_000,
        )
        events.append(
            _event(cluster_id=cluster).model_copy(update={field: getattr(scope, field)})
        )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = extract
        async with asyncio.timeout(2):
            await asyncio.gather(
                *(extract_user_profile(event, deps) for event in events)
            )
    assert len(deps.stores.profile.writes) == 2
    assert all([await deps.stores.profile.read(scope) is not None for scope in scopes])


# ── bounded extraction & monotonic watermark ─────────────────────────────


async def test_cluster_path_excludes_historical_members_and_keeps_new() -> None:
    """Only memcells with ``timestamp > last_profile_ts`` are sent to the LLM."""
    deps = make_deps()
    scope = _scope()
    deps.stores.profile.profiles[scope] = Profile(
        owner_id="u_alice",
        summary="prior",
        timestamp=1_700_000_002_000,
    )
    deps.stores.cluster.seed(
        scope,
        "user_memory",
        _cluster(
            cluster_id="cl_user00000001",
            members=["ep_old1", "ep_old2", "ep_new1", "ep_new2"],
            last_ts=1_700_000_004_000,
        ),
    )
    for ep_id, mc_id, ts in (
        ("ep_old1", "mc_old1", 1_700_000_001_000),
        ("ep_old2", "mc_old2", 1_700_000_002_000),  # equal to last_profile_ts -> excluded
        ("ep_new1", "mc_new1", 1_700_000_003_000),
        ("ep_new2", "mc_new2", 1_700_000_004_000),
    ):
        deps.indexes.episode.seed(_indexed_episode(scope, ep_id, mc_id))
        deps.stores.memcell.seed(mc_id, _memcell(mc_id, sender_id="u_alice", ts_ms=ts))

    new_profile = AlgoProfile.model_validate(
        {"owner_id": "u_alice", "summary": "updated", "timestamp": 1_700_000_004_000}
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=new_profile)
        await extract_user_profile(_event(memcell_id="mc_new2"), deps)

    extractor_cls.return_value.aextract.assert_awaited_once()
    (sent_memcells,) = extractor_cls.return_value.aextract.call_args.args
    assert [mc.timestamp for mc in sent_memcells] == [
        1_700_000_003_000,
        1_700_000_004_000,
    ]


async def test_cluster_path_falls_back_to_trigger_memcell_when_all_historical() -> None:
    """If every cluster member is <= last_profile_ts, send only the trigger memcell."""
    deps = make_deps()
    scope = _scope()
    deps.stores.profile.profiles[scope] = Profile(
        owner_id="u_alice",
        summary="newer",
        timestamp=1_700_000_010_000,
    )
    deps.stores.cluster.seed(
        scope,
        "user_memory",
        _cluster(
            cluster_id="cl_hist",
            members=["ep_h1", "ep_h2", "ep_h3"],
            last_ts=1_700_000_005_000,
        ),
    )
    for ep_id, mc_id, ts in (
        ("ep_h1", "mc_h1", 1_700_000_001_000),
        ("ep_h2", "mc_h2", 1_700_000_003_000),
        ("ep_h3", "mc_h3", 1_700_000_005_000),
    ):
        deps.indexes.episode.seed(_indexed_episode(scope, ep_id, mc_id))
        deps.stores.memcell.seed(mc_id, _memcell(mc_id, sender_id="u_alice", ts_ms=ts))

    returned = AlgoProfile.model_validate(
        {"owner_id": "u_alice", "summary": "merged", "timestamp": 1_700_000_003_000}
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=returned)
        await extract_user_profile(
            _event(cluster_id="cl_hist", memcell_id="mc_h2"), deps
        )

    extractor_cls.return_value.aextract.assert_awaited_once()
    (sent_memcells,) = extractor_cls.return_value.aextract.call_args.args
    assert [mc.items[0].id for mc in sent_memcells] == ["mc_h2_m1"]


async def test_oversized_backlog_is_chunked_by_count_and_char_budget() -> None:
    """Large backlogs are split sequentially so no LLM call exceeds configured caps."""
    deps = make_deps()
    scope = _scope()
    members = []
    for i in range(7):
        ep_id = f"ep_b{i}"
        mc_id = f"mc_b{i}"
        ts = 1_700_000_001_000 + i * 1_000
        members.append(ep_id)
        deps.indexes.episode.seed(_indexed_episode(scope, ep_id, mc_id))
        # Large message content (~600 chars each) to also exercise char cap.
        deps.stores.memcell.seed(
            mc_id,
            MemCell(
                items=[
                    ChatMessage(
                        id=f"{mc_id}_m1",
                        role="user",
                        content="x" * 600,
                        timestamp=ts,
                        sender_id="u_alice",
                    )
                ],
                timestamp=ts,
            ),
        )
    deps.stores.cluster.seed(
        scope,
        "user_memory",
        _cluster(
            cluster_id="cl_big",
            members=members,
            last_ts=1_700_000_007_000,
        ),
    )

    seen_batches: list[list[int]] = []
    seen_old_ts: list[int | None] = []

    async def fake_aextract(batch, *, sender_id, old_profile=None, **_kwargs):
        seen_batches.append([mc.timestamp for mc in batch])
        seen_old_ts.append(old_profile.timestamp if old_profile else None)
        return AlgoProfile.model_validate(
            {
                "owner_id": sender_id,
                "summary": f"after {batch[-1].timestamp}",
                "timestamp": batch[-1].timestamp,
            }
        )

    module = "everos.memory.strategies.extract_user_profile"
    with (
        patch(f"{module}.MAX_MEMCELLS_PER_PROFILE_CALL", 3),
        patch(f"{module}.MAX_PROFILE_PROMPT_CHARS", 1_500),
        patch(_EXTRACTOR) as extractor_cls,
    ):
        extractor_cls.return_value.aextract = fake_aextract
        await extract_user_profile(_event(cluster_id="cl_big", memcell_id="mc_b6"), deps)

    # Each memcell is ~664 chars -> max 2 per chunk under 1500 char cap -> 4 chunks (2,2,2,1).
    assert len(seen_batches) == 4
    assert all(len(batch) <= 3 for batch in seen_batches)
    assert [ts for batch in seen_batches for ts in batch] == [
        1_700_000_001_000 + i * 1_000 for i in range(7)
    ]
    # First call is INIT (None); subsequent calls chain the previous chunk's profile.
    assert seen_old_ts[0] is None
    assert seen_old_ts[1:] == [b[-1] for b in seen_batches[:-1]]
    assert deps.stores.profile.profiles[scope].timestamp == 1_700_000_007_000


async def test_single_oversized_memcell_makes_forward_progress() -> None:
    """A single memcell larger than MAX_PROFILE_PROMPT_CHARS still runs once."""
    deps = make_deps()
    scope = _scope()
    deps.stores.cluster.seed(
        scope,
        "user_memory",
        _cluster(
            cluster_id="cl_huge",
            members=["ep_huge"],
            last_ts=1_700_000_001_000,
        ),
    )
    deps.indexes.episode.seed(_indexed_episode(scope, "ep_huge", "mc_huge"))
    deps.stores.memcell.seed(
        "mc_huge",
        MemCell(
            items=[
                ChatMessage(
                    id="mc_huge_m1",
                    role="user",
                    content="y" * 5_000,
                    timestamp=1_700_000_001_000,
                    sender_id="u_alice",
                )
            ],
            timestamp=1_700_000_001_000,
        ),
    )

    module = "everos.memory.strategies.extract_user_profile"
    returned = AlgoProfile.model_validate(
        {"owner_id": "u_alice", "summary": "ok", "timestamp": 1_700_000_001_000}
    )
    with (
        patch(f"{module}.MAX_PROFILE_PROMPT_CHARS", 100),
        patch(_EXTRACTOR) as extractor_cls,
    ):
        extractor_cls.return_value.aextract = AsyncMock(return_value=returned)
        await extract_user_profile(
            _event(cluster_id="cl_huge", memcell_id="mc_huge"), deps
        )

    extractor_cls.return_value.aextract.assert_awaited_once()
    assert deps.stores.profile.profiles[scope].timestamp == 1_700_000_001_000


async def test_out_of_order_cluster_cannot_rewind_profile_timestamp() -> None:
    """Persisted profile timestamp is monotonic: max(last_profile_ts, new_ts)."""
    deps = make_deps()
    scope = _scope()
    existing_ts = 1_795_765_447_650
    older_ts = 1_795_761_868_760
    deps.stores.profile.profiles[scope] = Profile(
        owner_id="u_alice",
        summary="current",
        timestamp=existing_ts,
    )
    _seed(
        deps,
        scope,
        cluster_id="cl_older",
        entry_id="ep_older",
        memcell_id="mc_older",
        last_ts=older_ts,
    )
    older_profile = AlgoProfile.model_validate(
        {
            "owner_id": "u_alice",
            "summary": "updated with historical fact",
            "timestamp": older_ts,
        }
    )
    with patch(_EXTRACTOR) as extractor_cls:
        extractor_cls.return_value.aextract = AsyncMock(return_value=older_profile)
        await extract_user_profile(
            _event(cluster_id="cl_older", memcell_id="mc_older"), deps
        )

    stored = deps.stores.profile.profiles[scope]
    assert stored.summary == "updated with historical fact"
    assert stored.timestamp == existing_ts
