#### Video Endpoints #####

from typing import Final

from fastapi import APIRouter, Depends, File, Form, Request, Response, UploadFile
from fastapi.responses import ORJSONResponse
from pydantic import TypeAdapter
from starlette.datastructures import UploadFile as StarletteUploadFile

from litellm.llms.base_llm.managed_resources.isolation import can_access_resource
from litellm.proxy._types import *
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.http_parsing_utils import (  # noqa: F401  # legacy module exports
    _read_request_body,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    read_request_body,
)
from litellm.proxy.common_utils.openai_endpoint_utils import (
    get_custom_llm_provider_from_request_body,
    get_custom_llm_provider_from_request_headers,
    get_custom_llm_provider_from_request_query,
)
from litellm.proxy.image_endpoints.endpoints import batch_to_bytesio
from litellm.proxy.video_endpoints.check_video_cost import find_video_job_owner, record_pending_video_job
from litellm.proxy.video_endpoints.utils import (
    VideoRequestRoute,
    authorized_video_model,
    encode_character_id_in_response,
    encode_video_id_in_response,
    extract_model_from_target_model_names,
    fallback_requested_model,
    get_custom_provider_from_data,
    routable_model_name,
    video_reference_to_id,
)
from litellm.proxy.video_endpoints.video_budget_hold import (
    VideoBudgetHold,
    hold_video_budget,
    metadata_with_estimate,
    raise_video_budget_refusal,
    video_budget_locks,
)
from litellm.types.videos.utils import (
    decode_character_id_with_provider,
    decode_video_id_with_provider,
)

router: Final = APIRouter()
_OPAQUE_VALUE_ADAPTER: Final = TypeAdapter(object)


async def _refuse_unowned_video(video_id: str, user_api_key_dict: UserAPIKeyAuth) -> None:
    """Refuse a video the caller may not see, as if it did not exist.

    The provider answers for any id with the deployment's own account, so the only owner check is
    the job row the create endpoint stored. A caller may see a video they made, one their Team made,
    or any video as a proxy admin. An id with no row is refused too: every adapter on these routes
    stores one, so a missing row means nobody can show the video is theirs. With no database there
    are no rows and no Teams to keep apart, so nothing is refused.
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        return
    owner: Final = await find_video_job_owner(prisma_client, video_id)
    if owner is None or not can_access_resource(
        user_api_key_dict=user_api_key_dict,
        created_by=owner.created_by,
        resource_team_id=owner.team_id,
    ):
        raise ProxyException(message="Video not found", type="not_found_error", param="video_id", code=404)


@router.post(
    "/v1/videos",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.post(
    "/videos",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_generation(
    request: Request,
    fastapi_response: Response,
    input_reference: UploadFile | None = File(None),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Video generation endpoint for creating videos from text prompts.
    
    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos
    
    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1/videos" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{
            "model": "sora-2",
            "prompt": "A beautiful sunset over the ocean"
        }'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    # Read request body
    data: Final = await read_request_body(request=request)
    requested: Final = VideoRequestRoute.model_validate(data)
    if input_reference is not None:
        input_reference_file: Final = await batch_to_bytesio([input_reference])
        if input_reference_file:
            data["input_reference"] = input_reference_file[0]

    # Process request using ProxyBaseLLMRequestProcessing
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        async with video_budget_locks(user_api_key_dict):
            hold: Final = await hold_video_budget(
                user_api_key_dict,
                data,  # pyright: ignore[reportUnknownArgumentType]  # data is a bare dict upstream
                llm_router,
                prisma_client,
            )
            if not isinstance(hold, VideoBudgetHold):
                raise_video_budget_refusal(hold)
            metadata: Final = metadata_with_estimate(data.get("metadata"), hold)  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # data is a bare dict upstream
            if metadata is not None:
                data["metadata"] = dict(metadata)
            generated: Final[object] = await processor.base_process_llm_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type="avideo_generation",
                proxy_logging_obj=proxy_logging_obj,
                llm_router=llm_router,
                general_settings=general_settings,
                proxy_config=proxy_config,
                select_data_generator=select_data_generator,
                model=None,
                user_model=user_model,
                user_temperature=user_temperature,
                user_request_timeout=user_request_timeout,
                user_max_tokens=user_max_tokens,
                user_api_base=user_api_base,
                version=version,
            )
            requested_model: Final = routable_model_name(requested.model, llm_router, requested.custom_llm_provider)
            # Stamped before the job is stored, so the poller reads the deployment that created it from the id.
            encoded_response: Final[object] = encode_video_id_in_response(
                response=generated,
                fallback_provider=requested.custom_llm_provider,
                fallback_model_id=requested_model,
                requested_model=fallback_requested_model(requested_model, generated, llm_router),
            )
            await record_pending_video_job(
                encoded_response,
                user_api_key_dict,
                processor.data,  # pyright: ignore[reportUnknownMemberType, reportUnknownArgumentType]  # data is a bare dict upstream
                prisma_client,
                proxy_logging_obj,
                estimated_cost=hold.estimated_cost,
            )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return encoded_response


@router.get(
    "/v1/videos",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.get(
    "/videos",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_list(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Video list endpoint for retrieving a list of videos.
    
    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos
    
    Example:
    ```bash
    curl -X GET "http://localhost:4000/v1/videos" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    # Read query parameters
    query_params: Final = dict(request.query_params)
    data: Final[dict[str, object]] = {"query_params": query_params}

    # Extract custom_llm_provider from headers, query params, or body
    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
    )
    if custom_llm_provider:
        data["custom_llm_provider"] = custom_llm_provider
    # Process request using ProxyBaseLLMRequestProcessing
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        listed: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_list",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return listed


@router.get(
    "/v1/videos/{video_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.get(
    "/videos/{video_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_status(
    video_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Video status endpoint for retrieving video status and metadata.
    
    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos
    
    Example:
    ```bash
    curl -X GET "http://localhost:4000/v1/videos/video_123" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    await _refuse_unowned_video(video_id, user_api_key_dict)

    # Create data with video_id
    data: Final[dict[str, object]] = {"video_id": video_id}

    decoded: Final = decode_video_id_with_provider(video_id)
    provider_from_id: Final = decoded.get("custom_llm_provider")
    model_id_from_decoded: Final = decoded.get("model_id")

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
        or provider_from_id
        or "openai"
    )
    if custom_llm_provider:
        data["custom_llm_provider"] = custom_llm_provider

    resolved_model: Final = await authorized_video_model(decoded, llm_router, user_api_key_dict)
    if resolved_model:
        data["model"] = resolved_model

    # Process request using ProxyBaseLLMRequestProcessing
    processor: Final = ProxyBaseLLMRequestProcessing(data=data, served_model=decoded.get("served_model"))
    try:
        status: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_status",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return encode_video_id_in_response(
            response=status,
            fallback_provider=custom_llm_provider,
            fallback_model_id=model_id_from_decoded,
            polled_video=decoded,
        )


@router.get(
    "/v1/videos/{video_id}/content",
    dependencies=[Depends(user_api_key_auth)],
    response_class=Response,
    tags=["videos"],
)
@router.get(
    "/videos/{video_id}/content",
    dependencies=[Depends(user_api_key_auth)],
    response_class=Response,
    tags=["videos"],
)
async def video_content(
    video_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Video content endpoint for downloading video content.
    
    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos
    
    Example:
    ```bash
    curl -X GET "http://localhost:4000/v1/videos/{video_id}/content" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        --output video.mp4
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    await _refuse_unowned_video(video_id, user_api_key_dict)

    # Create data with video_id
    data: Final[dict[str, object]] = {"video_id": video_id}

    decoded: Final = decode_video_id_with_provider(video_id)
    provider_from_id: Final = decoded.get("custom_llm_provider")

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
        or provider_from_id
    )
    if custom_llm_provider:
        data["custom_llm_provider"] = custom_llm_provider

    resolved_model: Final = await authorized_video_model(decoded, llm_router, user_api_key_dict)
    if resolved_model:
        data["model"] = resolved_model
    # Process request using ProxyBaseLLMRequestProcessing
    processor: Final = ProxyBaseLLMRequestProcessing(data=data, served_model=decoded.get("served_model"))
    try:
        # Call the video content function directly to get raw bytes
        video_bytes: Final = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_content",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )

        # Return raw video bytes with proper content type
        return Response(
            content=video_bytes,
            media_type="video/mp4",
            headers={"Content-Disposition": f"attachment; filename=video_{video_id}.mp4"},
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post(
    "/v1/videos/{video_id}/remix",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.post(
    "/videos/{video_id}/remix",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_remix(
    video_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Video remix endpoint for remixing existing videos with new prompts.
    
    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos
    
    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1/videos/video_123/remix" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{
            "prompt": "A new version with different colors"
        }'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    await _refuse_unowned_video(video_id, user_api_key_dict)

    data: Final = await read_request_body(request=request)
    requested: Final = VideoRequestRoute.model_validate(data)
    data["video_id"] = video_id

    decoded: Final = decode_video_id_with_provider(video_id)
    provider_from_id: Final = decoded.get("custom_llm_provider")
    model_id_from_decoded: Final = decoded.get("model_id")

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or requested.custom_llm_provider
        or provider_from_id
    )
    if custom_llm_provider:
        data["custom_llm_provider"] = custom_llm_provider

    resolved_model: Final = await authorized_video_model(decoded, llm_router, user_api_key_dict)
    if resolved_model:
        data["model"] = resolved_model

    # Process request using ProxyBaseLLMRequestProcessing
    processor: Final = ProxyBaseLLMRequestProcessing(data=data, served_model=decoded.get("served_model"))
    try:
        remixed: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_remix",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return encode_video_id_in_response(
            response=remixed,
            fallback_provider=custom_llm_provider,
            fallback_model_id=model_id_from_decoded
            or routable_model_name(requested.model, llm_router, custom_llm_provider),
            requested_model=decoded.get("requested_model"),
        )


@router.post(
    "/v1/videos/characters",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.post(
    "/videos/characters",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_create_character(
    request: Request,
    fastapi_response: Response,
    video: UploadFile = File(...),
    name: str = Form(...),
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a character from an uploaded video file.

    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos/create-character

    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1/videos/characters" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -F "video=@character_video.mp4" \
        -F "name=my_character"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    video_file: Final = await batch_to_bytesio([video])
    if video_file:
        data["video"] = video_file[0]

    target_model_name: Final = extract_model_from_target_model_names(
        _OPAQUE_VALUE_ADAPTER.validate_python(data.get("target_model_names"))
    )
    if target_model_name and not data.get("model"):
        data["model"] = target_model_name

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or get_custom_provider_from_data(data=data)
        or "openai"
    )
    data["custom_llm_provider"] = custom_llm_provider

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: object = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_create_character",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
        if target_model_name:
            hidden_params: Final = getattr(response, "_hidden_params", {}) or {}
            provider_for_encoding: Final = hidden_params.get("custom_llm_provider") or custom_llm_provider or "openai"
            model_id_for_encoding: Final = hidden_params.get("model_id") or data.get("model")
            response = encode_character_id_in_response(
                response=response,
                custom_llm_provider=provider_for_encoding,
                model_id=model_id_for_encoding,
            )
        return response
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.get(
    "/v1/videos/characters/{character_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.get(
    "/videos/characters/{character_id}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_get_character(
    character_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Retrieve a character by ID.

    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos/get-character

    Example:
    ```bash
    curl -X GET "http://localhost:4000/v1/videos/characters/char_123" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    original_requested_character_id: Final = character_id
    data: Final[dict[str, object]] = {"character_id": character_id}

    decoded: Final = decode_character_id_with_provider(character_id)
    provider_from_id: Final = decoded.get("custom_llm_provider")
    model_id_from_decoded: Final = decoded.get("model_id")
    decoded_character_id: Final = decoded.get("character_id")
    if decoded_character_id:
        data["character_id"] = decoded_character_id

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
        or provider_from_id
        or "openai"
    )
    data["custom_llm_provider"] = custom_llm_provider

    if model_id_from_decoded and llm_router:
        resolved_model: Final = llm_router.registry().resolve(
            model_id_from_decoded, kind="from_id", custom_llm_provider=provider_from_id
        )
        if resolved_model:
            data["model"] = resolved_model

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        response: object = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_get_character",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
        if original_requested_character_id.startswith("character_"):
            provider_for_encoding: Final = provider_from_id or custom_llm_provider or "openai"
            model_id_for_encoding: Final = model_id_from_decoded
            response = encode_character_id_in_response(
                response=response,
                custom_llm_provider=provider_for_encoding,
                model_id=model_id_for_encoding,
            )
        return response
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post(
    "/v1/videos/edits",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.post(
    "/videos/edits",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_edit(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a video edit job.

    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos/create-edit

    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1/videos/edits" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{"prompt": "Make it brighter", "video": {"id": "video_123"}}'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    requested: Final = VideoRequestRoute.model_validate(data)
    uploaded_video: Final = data.pop("video", None)
    if isinstance(uploaded_video, StarletteUploadFile):
        video_files: Final = await batch_to_bytesio((uploaded_video,))
        if video_files:
            data["video"] = video_files[0]
        data["video_id"] = ""
    else:
        data["video_id"] = video_reference_to_id(uploaded_video)

    decoded: Final = decode_video_id_with_provider(data["video_id"])
    provider_from_id: Final = decoded.get("custom_llm_provider")
    model_id_from_decoded: Final = decoded.get("model_id")

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or get_custom_provider_from_data(data=data)
        or provider_from_id
        or "openai"
    )
    data["custom_llm_provider"] = custom_llm_provider

    resolved_model: Final = await authorized_video_model(decoded, llm_router, user_api_key_dict)
    if resolved_model:
        data["model"] = resolved_model

    processor: Final = ProxyBaseLLMRequestProcessing(data=data, served_model=decoded.get("served_model"))
    try:
        edited: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_edit",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return encode_video_id_in_response(
            response=edited,
            fallback_provider=custom_llm_provider,
            fallback_model_id=model_id_from_decoded
            or routable_model_name(requested.model, llm_router, custom_llm_provider),
            requested_model=decoded.get("requested_model"),
        )


@router.post(
    "/v1/videos/extensions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
@router.post(
    "/videos/extensions",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["videos"],
)
async def video_extension(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a video extension.

    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos/create-extension

    Example:
    ```bash
    curl -X POST "http://localhost:4000/v1/videos/extensions" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{"prompt": "Continue the scene", "seconds": "5", "video": {"id": "video_123"}}'
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = await read_request_body(request=request)
    requested: Final = VideoRequestRoute.model_validate(data)
    data["video_id"] = video_reference_to_id(data.pop("video", None))

    decoded: Final = decode_video_id_with_provider(data["video_id"])
    provider_from_id: Final = decoded.get("custom_llm_provider")
    model_id_from_decoded: Final = decoded.get("model_id")

    custom_llm_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or get_custom_provider_from_data(data=data)
        or provider_from_id
        or "openai"
    )
    data["custom_llm_provider"] = custom_llm_provider

    resolved_model: Final = await authorized_video_model(decoded, llm_router, user_api_key_dict)
    if resolved_model:
        data["model"] = resolved_model

    processor: Final = ProxyBaseLLMRequestProcessing(data=data, served_model=decoded.get("served_model"))
    try:
        extended: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_extension",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return encode_video_id_in_response(
            response=extended,
            fallback_provider=custom_llm_provider,
            fallback_model_id=model_id_from_decoded
            or routable_model_name(requested.model, llm_router, custom_llm_provider),
            requested_model=decoded.get("requested_model"),
        )
