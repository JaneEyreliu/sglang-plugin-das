from __future__ import annotations

import functools
import importlib
import types
from http import HTTPStatus


ENCODER_INTERNAL_ERROR = "Internal encoder error"


def _is_public_error(error):
    from sglang.srt.disaggregation.encoder.server import MMError
    from sglang.srt.utils import CLIENT_MEDIA_EXCEPTIONS

    return isinstance(error, (MMError, TimeoutError, NotImplementedError) + CLIENT_MEDIA_EXCEPTIONS)


def public_error_message(error):
    return str(error) if _is_public_error(error) else ENCODER_INTERNAL_ERROR


def http_status_for(error):
    from sglang.srt.disaggregation.encoder.server import MMError
    from sglang.srt.utils import CLIENT_MEDIA_EXCEPTIONS

    if isinstance(error, MMError):
        return int(error.code)
    if isinstance(error, (TimeoutError,)):
        return int(HTTPStatus.GATEWAY_TIMEOUT)
    if isinstance(error, CLIENT_MEDIA_EXCEPTIONS + (NotImplementedError,)):
        return int(HTTPStatus.BAD_REQUEST)
    return int(HTTPStatus.INTERNAL_SERVER_ERROR)


@functools.lru_cache(maxsize=None)
def resolve_method(module_name, name):
    from hcu_sglang.disagg import encoder_error_methods as methods
    from sglang.srt.utils import CLIENT_MEDIA_EXCEPTIONS

    module = importlib.import_module(module_name)
    namespace = vars(module).copy()
    namespace.update(
        HTTPStatus=HTTPStatus,
        CLIENT_MEDIA_EXCEPTIONS=CLIENT_MEDIA_EXCEPTIONS + (NotImplementedError,),
        ENCODER_INTERNAL_ERROR=ENCODER_INTERNAL_ERROR,
        _http_status_for=http_status_for,
        _public_error_message=public_error_message,
    )
    for helper in ("_publish_pipeline_error",):
        raw = getattr(methods, helper)
        namespace[helper] = types.FunctionType(raw.__code__, namespace, helper, raw.__defaults__)
    raw = getattr(methods, name)
    result = types.FunctionType(raw.__code__, namespace, name, raw.__defaults__)
    result.__kwdefaults__ = raw.__kwdefaults__
    return result


def replacement(module_name, name):
    async def call(*args, **kwargs):
        return await resolve_method(module_name, name)(*args, **kwargs)

    call.__name__ = name
    return call


def before_launch_server(*args, **kwargs):
    from sglang.srt.disaggregation.encoder import http_server, runtime

    http_server.execute_encode_pipeline = runtime.execute_encode_pipeline
    for route in http_server.app.routes:
        name = getattr(getattr(route, "endpoint", None), "__name__", None)
        if name in ("handle_encode_request", "handle_scheduler_receive_meta_data"):
            endpoint = replacement(http_server.__name__, name)
            setattr(http_server, name, endpoint)
            route.endpoint = endpoint
            route.dependant.call = endpoint
    resolve_method.cache_clear()


def around_fail_and_release(original, waiting, error_msg, error_code=None):
    return original(waiting, error_msg, int(error_code or HTTPStatus.INTERNAL_SERVER_ERROR))


def around_stage_errors(original, encoder, requests, modality, exc):
    if not _is_public_error(exc):
        from sglang.srt.disaggregation.encoder.server import InternalError, logger

        logger.error("Rank %s unexpected encoder error", encoder.rank, exc_info=exc)
        exc = InternalError(ENCODER_INTERNAL_ERROR)
    return original(encoder, requests, modality, exc)


def register_hooks():
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    base = "sglang.srt.disaggregation.encoder"
    for module, name in (
        ("server", "EncoderMetaRegistry.publish"),
        ("runtime", "execute_encode_pipeline"),
        ("runtime", "_dp_worker_handle_request"),
        ("http_server", "handle_encode_request"),
        ("http_server", "handle_scheduler_receive_meta_data"),
    ):
        module_name = f"{base}.{module}"
        HookRegistry.register(f"{module_name}.{name}", replacement(module_name, name.split(".")[-1]), HookType.REPLACE)
    HookRegistry.register(f"{base}.http_server.launch_server", before_launch_server, HookType.BEFORE)
    HookRegistry.register(f"{base}.receiver.WaitingMMRequestBase._fail_and_release", around_fail_and_release, HookType.AROUND)
    HookRegistry.register(f"{base}.server.MMEncoder._stage_errors", around_stage_errors, HookType.AROUND)
