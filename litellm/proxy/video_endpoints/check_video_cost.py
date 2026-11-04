"""
Bills video jobs once the provider finishes them.

A video adapter that bills when the job finishes marks the created VideoObject with
VIDEO_COST_POLL_ID_KEY, and the create endpoint calls record_pending_video_job, which stores
the job and the identity that created it in LiteLLM_ManagedObjectTable with file_purpose
'video'. CheckVideoCost runs on the proxy scheduler. Each cycle it checks the jobs it checked
longest ago, and bills each finished one exactly once, to the key that created it. A job that
ends without a reported cost closes unbilled.

An adapter that bills the whole job at create leaves no mark. Its job is stored already billed
(batch_processed), only as the record of who made it, so the poller and unbilled_video_estimate skip
it. MiniMax bills at create too, but marks a job with a reference video, whose seconds MiniMax reports
only when it finishes. The poller bills those seconds alone on the finish row.

The caller's own status checks and downloads never bill (NON_INFERENCE_CALL_TYPES), so spend
does not depend on the caller polling, or on how often. Every path that leaves a job unbilled
logs an error and sends a failed-tracking alert.

Each pending row also stores the create-time price estimate (PollRecord.estimated_cost) that
video_budget_hold.py holds against the creator's key and Team budgets; unbilled_video_estimate sums
the estimates of jobs not yet billed. Billing still uses only what the provider reports.

The finish spend row keeps the provider's whole status answer, with the query string cut off
every web address in it: a finished video's download link is signed in its query string, and
spend logs are kept long after the link should stop working.

The finish spend row's request id is the video id plus _video_cost, so it is not dropped as a
duplicate of the create row. Its start and end are the job's lifetime, which is what the logs
page shows as Duration. Its model field is the deployment wire model (litellm_params.model),
same as the create row, not the provider status payload's model name.

The same row says who made the video: the status, download, and remix endpoints read it with
find_video_job_owner and refuse a caller who may not see it.

Callers: the /videos create endpoint (record_pending_video_job), the status, download, and remix
endpoints (find_video_job_owner), video_budget_hold.py (unbilled_video_estimate), and
ProxyStartupEvent.initialize_scheduled_background_jobs (CheckVideoCost).
"""

import math
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Protocol, cast
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import (
    INTERNAL_CALL_ORIGIN_METADATA_KEY,
    MANAGED_OBJECT_STALENESS_CUTOFF_DAYS,
    MAX_OBJECTS_PER_POLL_CYCLE,
)
from litellm.types.utils import BACKGROUND_VIDEO_COST_POLL_CALL_ORIGIN
from litellm.types.videos.utils import (
    PROVIDER_RESPONSE_KEY,
    PROVIDER_TASK_ID_KEY,
    VIDEO_COST_POLL_ID_KEY,
    decode_video_id_with_provider,
)

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging
    from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router
    from litellm.types.router import Deployment, GenericLiteLLMParams
    from litellm.types.videos.main import VideoObject

VIDEO_FILE_PURPOSE: Final = "video"
CHECK_VIDEO_COST_USER_AGENT: Final = "LiteLLM Proxy/CheckVideoCost"
TERMINAL_VIDEO_JOB_STATUSES: Final = ("completed", "failed", "stale_expired")
# A finished job bills whatever its provider reported, so a provider that charges
# for a failed or cancelled job is still billed.
PROVIDER_FINISHED_VIDEO_STATUSES: Final = frozenset({"completed", "failed", "cancelled", "expired"})
# More unbilled jobs than this for one key or Team is far past any budget; the newest are summed.
UNBILLED_ESTIMATE_LOOKUP_LIMIT: Final = 1000


class VideoCostAlerts(Protocol):
    """ProxyLogging's alert for spend the proxy could not record."""

    async def failed_tracking_alert(self, error_message: str, failing_model: str) -> None: ...


class _VideoJobRow(Protocol):
    """The LiteLLM_ManagedObjectTable columns this poller reads."""

    @property
    def id(self) -> str: ...
    @property
    def unified_object_id(self) -> str: ...
    @property
    def status(self) -> str | None: ...
    @property
    def file_object(self) -> object: ...
    @property
    def created_at(self) -> datetime: ...
    @property
    def created_by(self) -> str | None: ...
    @property
    def team_id(self) -> str | None: ...


class _VideoJobTable(Protocol):
    async def create(self, data: Mapping[str, object]) -> object: ...

    async def find_first(self, where: Mapping[str, object]) -> _VideoJobRow | None: ...

    async def find_many(
        self, where: Mapping[str, object], take: int, order: Mapping[str, str]
    ) -> Sequence[_VideoJobRow]: ...

    async def update(self, where: Mapping[str, object], data: Mapping[str, object]) -> object: ...

    async def update_many(self, where: Mapping[str, object], data: Mapping[str, object]) -> int: ...


def _video_jobs(prisma_client: "PrismaClient") -> _VideoJobTable:
    return cast(_VideoJobTable, prisma_client.db.litellm_managedobjecttable)  # cast-ok: generated Prisma client


class VideoJobOwner(BaseModel):
    """Who made a video job: the creator's user id and Team, as its row stores them."""

    model_config = ConfigDict(frozen=True)

    created_by: str | None
    team_id: str | None


async def find_video_job_owner(prisma_client: "PrismaClient", video_id: str) -> VideoJobOwner | None:
    """The owner of the video job stored under the id its caller holds, or None when no job has that id."""
    row: Final = await _video_jobs(prisma_client).find_first(
        where={"unified_object_id": video_id, "file_purpose": VIDEO_FILE_PURPOSE}
    )
    return None if row is None else VideoJobOwner(created_by=row.created_by, team_id=row.team_id)


class PollRecord(BaseModel):
    """What record_pending_video_job stores in file_object for the poller."""

    model_config = ConfigDict(frozen=True)

    poll_video_id: str
    custom_llm_provider: str
    model_id: str
    # The creator's spend metadata, captured at create so a later rename or
    # key rotation cannot move the charge.
    metadata: Mapping[str, object] = Field(default_factory=lambda: MappingProxyType({}))
    # Dollars held against the creator's budgets until the job is billed. None on rows from before holds.
    estimated_cost: float | None = None


async def _alert(alerts: VideoCostAlerts, message: str, model: str = "") -> None:
    verbose_proxy_logger.error(message)
    try:
        await alerts.failed_tracking_alert(error_message=message, failing_model=model)
    except Exception as e:
        verbose_proxy_logger.error("CheckVideoCost: could not send the alert: %s", e)


def _unbilled(video_id: str, reason: str) -> str:
    return f"CheckVideoCost: video {video_id} will not be billed: {reason}"


def _unowned(video_id: str, reason: str) -> str:
    return f"CheckVideoCost: video {video_id} has no owner record, so its status and download are refused: {reason}"


def _creator_identity(user_api_key_dict: "UserAPIKeyAuth", request_tags: Sequence[str]) -> Mapping[str, object]:
    """The spend metadata the create request itself would have billed under."""
    fields: Final = (
        ("user_api_key", user_api_key_dict.api_key),
        ("user_api_key_hash", user_api_key_dict.api_key),
        ("user_api_key_alias", user_api_key_dict.key_alias),
        ("user_api_key_user_id", user_api_key_dict.user_id),
        ("user_api_key_user_email", user_api_key_dict.user_email),
        ("user_api_key_team_id", user_api_key_dict.team_id),
        ("user_api_key_team_alias", user_api_key_dict.team_alias),
        ("user_api_key_org_id", user_api_key_dict.org_id),
        ("user_api_key_org_alias", user_api_key_dict.organization_alias),
        ("user_api_key_project_id", user_api_key_dict.project_id),
        ("user_api_key_end_user_id", user_api_key_dict.end_user_id),
        ("tags", tuple(request_tags) or None),
    )
    return MappingProxyType({key: value for key, value in fields if value is not None})


def _request_tags(request_data: Mapping[str, object]) -> tuple[str, ...]:
    from litellm.proxy.pass_through_endpoints.llm_provider_handlers.batch_attribution import (
        request_tags_from_metadata,
    )

    metadata: Final = request_data.get("metadata")
    if not isinstance(metadata, Mapping):
        return ()
    return tuple(request_tags_from_metadata(cast("Mapping[str, object]", metadata)) or ())  # cast-ok: request JSON


def _poll_id(response: object) -> str | None:
    hidden_params: Final[object] = getattr(response, "_hidden_params", None)
    if not isinstance(hidden_params, Mapping):
        return None
    poll_id: Final[object] = cast("Mapping[str, object]", hidden_params).get(VIDEO_COST_POLL_ID_KEY)  # cast-ok: SDK
    return poll_id if isinstance(poll_id, str) and poll_id else None


def _pending_row(
    response: object,
    video_id: str,
    poll_id: str,
    user_api_key_dict: "UserAPIKeyAuth",
    request_data: Mapping[str, object],
    estimated_cost: float | None,
) -> Mapping[str, object]:
    decoded: Final = decode_video_id_with_provider(video_id)
    provider: Final = decoded.get("custom_llm_provider")
    # The proxy stamps the deployment that created the job into deployment_id; model_id is the group the
    # caller asked for. An id with no deployment_id falls back to model_id, as directive/v1.108 wrote it.
    model_id: Final = decoded.get("deployment_id") or decoded.get("model_id")
    if not provider or not model_id:
        raise ValueError("its id names no provider deployment")
    record: Final = PollRecord(
        poll_video_id=poll_id,
        custom_llm_provider=provider,
        model_id=model_id,
        metadata=_creator_identity(user_api_key_dict, _request_tags(request_data)),
        estimated_cost=estimated_cost,
    )
    return {  # mutable-ok: prisma's query builder rejects a Mapping
        "unified_object_id": video_id,
        # Prefixed so a video task id can never match a batch id that
        # enforce_batch_object_access looks up by model_object_id.
        "model_object_id": f"{VIDEO_FILE_PURPOSE}:{provider}:{poll_id}",
        "file_object": record.model_dump_json(),
        "file_purpose": VIDEO_FILE_PURPOSE,
        "status": _job_status(response),
        **_creator_columns(user_api_key_dict),
    }


def _owner_row(response: object, video_id: str, user_api_key_dict: "UserAPIKeyAuth") -> Mapping[str, object]:
    return {  # mutable-ok: prisma's query builder rejects a Mapping
        "unified_object_id": video_id,
        "model_object_id": f"{VIDEO_FILE_PURPOSE}:billed-at-create:{video_id}",
        "file_object": "{}",
        "file_purpose": VIDEO_FILE_PURPOSE,
        "status": _job_status(response),
        "batch_processed": True,
        **_creator_columns(user_api_key_dict),
    }


def _job_status(response: object) -> str:
    status: Final[object] = getattr(response, "status", None)
    return status if isinstance(status, str) and status else "queued"


def _creator_columns(user_api_key_dict: "UserAPIKeyAuth") -> Mapping[str, object]:
    return MappingProxyType(
        {
            "created_by": user_api_key_dict.user_id,
            "updated_by": user_api_key_dict.user_id,
            "team_id": user_api_key_dict.team_id,
            "org_id": user_api_key_dict.org_id,
            "api_key": user_api_key_dict.api_key,
        }
    )


async def record_pending_video_job(
    response: object,
    user_api_key_dict: "UserAPIKeyAuth",
    request_data: Mapping[str, object],
    prisma_client: "PrismaClient | None",
    alerts: VideoCostAlerts,
    estimated_cost: float | None = None,
) -> None:
    """Store a created job and who made it: for CheckVideoCost to bill when its adapter marked it, else already billed.

    Never raises: the provider has already accepted the job, and failing the response
    now would still bill nobody and would lose the caller its video id.
    """
    poll_id: Final = _poll_id(response)
    video_id: Final[object] = getattr(response, "id", None)
    if not isinstance(video_id, str) or not video_id:
        if poll_id is not None:
            await _alert(alerts, _unbilled(str(video_id), "the created video has no id"))
        return
    if prisma_client is None:
        # With no database the proxy records no spend at all, so there is nothing to bill against.
        if poll_id is not None:
            verbose_proxy_logger.warning("CheckVideoCost: no database, so video %s will not be billed", video_id)
        return
    try:
        row: Final = (
            _owner_row(response, video_id, user_api_key_dict)
            if poll_id is None
            else _pending_row(response, video_id, poll_id, user_api_key_dict, request_data, estimated_cost)
        )
        await _video_jobs(prisma_client).create(data=row)
    except Exception as e:
        reason: Final = f"it could not be recorded: {e}"
        await _alert(alerts, _unowned(video_id, reason) if poll_id is None else _unbilled(video_id, reason))


async def unbilled_video_estimate(prisma_client: "PrismaClient", owner: Mapping[str, str]) -> float:
    """Dollars estimated for this owner's video jobs not yet billed. owner is a team_id or api_key filter.

    A job stops counting once the poller claims it (batch_processed), which is when its spend is written.
    """
    jobs: Final = await _video_jobs(prisma_client).find_many(
        where={  # mutable-ok: prisma's query builder rejects a Mapping
            **owner,
            "file_purpose": VIDEO_FILE_PURPOSE,
            "batch_processed": False,
        },
        take=UNBILLED_ESTIMATE_LOOKUP_LIMIT,
        order={"created_at": "desc"},  # mutable-ok: prisma's query builder rejects a Mapping
    )
    records: Final = (_poll_record(job) for job in jobs)
    estimates: Final = (record.estimated_cost for record in records if record is not None)
    return math.fsum(
        estimate for estimate in estimates if estimate is not None and math.isfinite(estimate) and estimate > 0
    )


def _poll_record(job: _VideoJobRow) -> PollRecord | None:
    try:
        if isinstance(job.file_object, (str, bytes)):
            return PollRecord.model_validate_json(job.file_object)
        return PollRecord.model_validate(job.file_object)
    except ValidationError:
        return None


def _video_config(provider: str) -> "BaseVideoConfig | None":
    import litellm
    from litellm.utils import ProviderConfigManager

    try:
        llm_provider: Final = litellm.LlmProviders(provider)
    except ValueError:
        return None
    return ProviderConfigManager.get_provider_video_config(model=None, provider=llm_provider)


def _positive_unix_time(value: object) -> datetime | None:
    """A provider timestamp in seconds, or nothing when the field was omitted or filled with 0."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return None
    return datetime.fromtimestamp(value, timezone.utc)


def _generation_times(job: _VideoJobRow, video: "VideoObject") -> tuple[datetime, datetime]:
    """When the job was recorded, and when it finished.

    The finish row's Duration column is this span. The video object's own created_at is
    not the start: adapters fill 0 when the provider omits it.
    """
    end: Final = _positive_unix_time(video.completed_at) or datetime.now(timezone.utc)
    start: Final = job.created_at
    if not isinstance(start, datetime):
        return end, end
    aware: Final = start if start.tzinfo is not None else start.replace(tzinfo=timezone.utc)
    if aware > end:
        return end, end
    return aware, end


def _poller_litellm_params(
    deployment: "Deployment",
    credentials: Mapping[str, object],
) -> "GenericLiteLLMParams":
    """Deployment params for a background status poll.

    ``get_deployment_credentials_with_provider`` keeps only credential fields, but
    video rates are authored on ``litellm_params``. Create already sees the full
    deployment; the poller must match that or MiniMax jobs finish unbilled.
    """
    from litellm.types.router import GenericLiteLLMParams

    merged: dict[str, object] = dict(  # mutable-ok: pydantic input
        deployment.litellm_params.model_dump(exclude_none=True)
    )
    merged.update(credentials)
    merged["model"] = deployment.litellm_params.model
    merged["model_info"] = deployment.model_info.model_dump(exclude_none=True)
    return GenericLiteLLMParams.model_validate(MappingProxyType(merged))


def _finish_spend_log_model(deployment: "Deployment | None", video: "VideoObject") -> str:
    """The model name on the finish spend row matches the create row (deployment wire model)."""
    if deployment is not None:
        wire_model: Final = deployment.litellm_params.model
        if isinstance(wire_model, str) and wire_model:
            return wire_model
    provider_model: Final = video.model
    return provider_model if isinstance(provider_model, str) else ""


def _reported_cost(video: "VideoObject") -> float | None:
    usage: Final[object] = video.usage
    if not isinstance(usage, Mapping):
        return None
    cost: Final[object] = cast("Mapping[str, object]", usage).get("provider_reported_cost_usd")  # cast-ok: SDK usage
    if isinstance(cost, bool) or not isinstance(cost, (int, float)) or cost <= 0:
        return None
    return float(cost)


class CheckVideoCost:
    def __init__(
        self,
        prisma_client: "PrismaClient",
        llm_router: "Router",
        alerts: VideoCostAlerts,
    ) -> None:
        self.prisma_client: Final = prisma_client
        self.llm_router: Final = llm_router
        self.alerts: Final = alerts

    @property
    def jobs(self) -> _VideoJobTable:
        # Proxy startup tests stand in a client with no db attribute. The table
        # is only needed when a billing cycle runs.
        return _video_jobs(self.prisma_client)

    async def check_video_cost(self) -> None:
        try:
            await self._expire_stale_jobs()
        except Exception as e:
            verbose_proxy_logger.warning("CheckVideoCost: stale sweep failed (poll will continue): %s", e)

        # Every check rewrites the row, so ordering by updated_at sends a job that cannot be
        # billed yet to the back, instead of letting it hold a slot in every cycle.
        jobs: Final = await self.jobs.find_many(
            where={  # mutable-ok: prisma's query builder rejects a Mapping
                "file_purpose": VIDEO_FILE_PURPOSE,
                "batch_processed": False,
                "status": {"not_in": [*TERMINAL_VIDEO_JOB_STATUSES]},  # mutable-ok: prisma needs a dict
            },
            take=MAX_OBJECTS_PER_POLL_CYCLE,
            order={"updated_at": "asc"},  # mutable-ok: prisma's query builder rejects a Mapping
        )
        for job in jobs:
            try:
                await self._check_job(job)
            except Exception as e:
                verbose_proxy_logger.error(
                    "CheckVideoCost: could not check video %s; retrying later: %s", job.unified_object_id, e
                )
                await self._touch(job)

    async def _expire_stale_jobs(self) -> None:
        """A job the provider has not finished within the staleness window never will; stop polling it."""
        cutoff: Final = datetime.now(timezone.utc) - timedelta(days=MANAGED_OBJECT_STALENESS_CUTOFF_DAYS)
        expired: Final = await self.jobs.update_many(
            where={  # mutable-ok: prisma's query builder rejects a Mapping
                "file_purpose": VIDEO_FILE_PURPOSE,
                "batch_processed": False,
                "created_at": {"lt": cutoff},  # mutable-ok: prisma needs a dict
            },
            data={"status": "stale_expired", "batch_processed": True},  # mutable-ok: prisma needs a dict
        )
        if expired > 0:
            await _alert(
                self.alerts,
                f"CheckVideoCost: gave up on {expired} video jobs that did not finish within "
                f"{MANAGED_OBJECT_STALENESS_CUTOFF_DAYS} days; they will not be billed",
            )

    async def _check_job(self, job: _VideoJobRow) -> None:
        record: Final = _poll_record(job)
        if record is None:
            await self._close_unbilled(job, "failed", "its poll record cannot be read")
            return
        config: Final = _video_config(record.custom_llm_provider)
        if config is None:
            reason: Final = f"{record.custom_llm_provider} has no video adapter"
            await self._close_unbilled(job, "failed", reason, record.model_id)
            return
        video: Final = await self._fetch_status(record, config)
        if video is None:
            await self._touch(job)
            return
        if video.status not in PROVIDER_FINISHED_VIDEO_STATUSES:
            await self._set_status(job, video.status)
            return
        closed_status: Final = "completed" if video.status == "completed" else "failed"
        cost: Final = _reported_cost(video)
        if cost is None and closed_status == "completed":
            await self._close_unbilled(job, closed_status, "it finished but reported no cost", record.model_id)
            return
        if cost is None:
            await self._set_status(job, closed_status, processed=True)
            return
        if not await self._claim(job):
            return
        try:
            await self._bill(job, record, video, cost)
        except Exception:
            await self._release(job)
            raise
        await self._set_status(job, closed_status)

    async def _set_status(self, job: _VideoJobRow, status: str, processed: bool = False) -> None:
        data: Final = (
            {"status": status, "batch_processed": True}  # mutable-ok: prisma needs a dict
            if processed
            else {"status": status}  # mutable-ok: prisma needs a dict
        )
        await self.jobs.update(where={"id": job.id}, data=data)  # mutable-ok: prisma's query builder rejects a Mapping

    async def _touch(self, job: _VideoJobRow) -> None:
        try:
            await self._set_status(job, job.status or "queued")
        except Exception as e:
            verbose_proxy_logger.error("CheckVideoCost: could not requeue video %s: %s", job.unified_object_id, e)

    async def _close_unbilled(self, job: _VideoJobRow, status: str, reason: str, model: str = "") -> None:
        await self._set_status(job, status, processed=True)
        await _alert(self.alerts, _unbilled(job.unified_object_id, reason), model)

    async def _claim(self, job: _VideoJobRow) -> bool:
        """Every pod runs this poller; only the one whose flip from unbilled succeeds may bill the job."""
        claimed: Final = await self.jobs.update_many(
            where={"id": job.id, "batch_processed": False},  # mutable-ok: prisma's query builder rejects a Mapping
            data={"batch_processed": True},  # mutable-ok: prisma's query builder rejects a Mapping
        )
        return claimed > 0

    async def _release(self, job: _VideoJobRow) -> None:
        try:
            await self.jobs.update_many(
                where={"id": job.id, "batch_processed": True},  # mutable-ok: prisma's query builder rejects a Mapping
                data={"batch_processed": False},  # mutable-ok: prisma's query builder rejects a Mapping
            )
        except Exception as e:
            reason: Final = f"its claim could not be released after a failed charge: {e}"
            await _alert(self.alerts, _unbilled(job.unified_object_id, reason))

    async def _fetch_status(self, record: PollRecord, config: "BaseVideoConfig") -> "VideoObject | None":
        """The provider's view of the job, or nothing while its deployment is gone or paused.

        The caller-facing status route logs through every proxy callback, and its call type
        bills nothing, so the poller calls the status handler with a logging object nobody reports.
        """
        from litellm.main import base_llm_http_handler

        deployment: Final = self.llm_router.get_deployment(model_id=record.model_id)
        credentials: Final = self.llm_router.get_deployment_credentials_with_provider(record.model_id)
        if deployment is None or credentials is None:
            verbose_proxy_logger.warning(
                "CheckVideoCost: deployment %s is gone or paused, so video %s waits for it",
                record.model_id,
                record.poll_video_id,
            )
            return None
        litellm_params: Final = _poller_litellm_params(deployment, credentials)
        api_key: Final = credentials.get("api_key")
        return await base_llm_http_handler.async_video_status_handler(  # pyright: ignore[reportUnknownMemberType]  # its litellm_params and logging_obj are untyped
            video_id=record.poll_video_id,
            video_status_provider_config=config,
            custom_llm_provider=record.custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=_logging_obj("", None, {}, record.custom_llm_provider),  # mutable-ok: Logging writes into it
            api_key=api_key if isinstance(api_key, str) else None,
        )

    async def _bill(self, job: _VideoJobRow, record: PollRecord, video: "VideoObject", cost: float) -> None:
        deployment: Final = self.llm_router.get_deployment(model_id=record.model_id)
        # The spend row names the video the caller holds, not the provider's task id.
        # The provider's whole answer rides in usage because spend logs keep usage extras
        # (additional_usage_values) even with prompt and response storage off. The caller's
        # own copy of the video never carries it.
        provider_response: Final[object] = _without_link_signatures(
            video._hidden_params.get(PROVIDER_RESPONSE_KEY)  # pyright: ignore[reportPrivateUsage]
        )
        billed_usage: Final = {**(video.usage or {}), PROVIDER_RESPONSE_KEY: provider_response}
        billed: Final = video.model_copy(update=MappingProxyType({"id": job.unified_object_id, "usage": billed_usage}))
        billed._hidden_params = {  # pyright: ignore[reportPrivateUsage]  # logging reads the cost here  # mutable-ok: logging writes into it
            **video._hidden_params,  # pyright: ignore[reportPrivateUsage]  # the adapter's facts carry over
            "response_cost": cost,
            "model_id": record.model_id,
        }
        task_id: Final[object] = video._hidden_params.get(PROVIDER_TASK_ID_KEY)  # pyright: ignore[reportPrivateUsage]
        metadata: Final = {  # mutable-ok: the success handler writes hidden_params into this metadata
            **record.metadata,
            # The one free-form key spend logs keep, so the dashboard shows the provider's task id.
            "spend_logs_metadata": {PROVIDER_TASK_ID_KEY: task_id},
            **_failure_metadata(video),
            "model_info": {"id": record.model_id},  # mutable-ok: spend logs read the deployment id here
            "model_group": deployment.model_name if deployment is not None else None,
            INTERNAL_CALL_ORIGIN_METADATA_KEY: BACKGROUND_VIDEO_COST_POLL_CALL_ORIGIN,
        }
        request: Final = {"headers": {"user-agent": CHECK_VIDEO_COST_USER_AGENT}}  # mutable-ok: logging reads a dict
        params: Final[dict[str, object]] = {  # mutable-ok: Logging writes into it
            "proxy_server_request": request,
            "metadata": metadata,
        }
        model: Final = _finish_spend_log_model(deployment, video)
        logging_obj: Final = _logging_obj(model, "<video_cost_poll>", params, record.custom_llm_provider)
        start_time, end_time = _generation_times(job, video)
        await logging_obj.async_success_handler(result=billed, start_time=start_time, end_time=end_time)


def _failure_metadata(video: "VideoObject") -> Mapping[str, object]:
    """Spend-log fields that show a billed job the provider did not complete as a failure, with its reason."""
    if video.status == "completed":
        return MappingProxyType({})
    error: Final[object] = video.error
    fields: Final = error if isinstance(error, Mapping) else {}
    code: Final[object] = cast("Mapping[str, object]", fields).get("code")  # cast-ok: provider JSON
    message: Final[object] = cast("Mapping[str, object]", fields).get("message")  # cast-ok: provider JSON
    return MappingProxyType(
        {
            "status": "failure",
            "error_information": {
                "error_code": str(code) if code is not None else "",
                "error_class": f"VideoJob{video.status.capitalize()}",
                "error_message": message if isinstance(message, str) else f"The job ended {video.status}",
                "llm_provider": "",
                "traceback": "",
            },
        }
    )


def _without_link_signatures(value: object) -> object:
    """The provider's answer with every web address cut back to its scheme, host, and path."""
    if isinstance(value, str):
        if not value.startswith(("http://", "https://")):
            return value
        parts: Final = urlsplit(value)
        return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))
    if isinstance(value, Mapping):
        mapping: Final = cast(Mapping[object, object], value)
        return {  # mutable-ok: serialized into the spend log
            key: _without_link_signatures(item) for key, item in mapping.items()
        }
    if isinstance(value, list | tuple):
        items: Final = cast(Sequence[object], value)
        return [_without_link_signatures(item) for item in items]  # mutable-ok: serialized into the spend log
    return value


def _logging_obj(
    model: str,
    prompt: str | None,
    litellm_params: dict[str, object],  # mutable-ok: Logging writes into its litellm_params
    custom_llm_provider: str,
) -> "LiteLLMLogging":
    """A logging object for one poller call. Only the object passed to async_success_handler reports anywhere."""
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLogging

    logging_obj: Final = LiteLLMLogging(
        model=model,
        messages=[{"role": "user", "content": prompt}] if prompt else [],  # mutable-ok: Logging's messages is a list
        stream=False,
        call_type="avideo_retrieve",
        start_time=datetime.now(),
        litellm_call_id=str(uuid.uuid4()),
        function_id=str(uuid.uuid4()),
    )
    logging_obj.update_environment_variables(  # pyright: ignore[reportUnknownMemberType]  # its dict parameters are untyped
        litellm_params=litellm_params,
        optional_params={},  # mutable-ok: Logging writes into its optional_params
        custom_llm_provider=custom_llm_provider,
    )
    return logging_obj
