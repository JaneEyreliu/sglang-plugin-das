from __future__ import annotations


async def publish(
    self,
    req_id: str,
    nbytes: int,
    embedding_len: int,
    embedding_dim: int,
    error: Optional[str] = None,
    error_code: Optional[int] = None,
) -> None:
    """Publish per-part metadata (or an error), wake waiters, arm the sweep."""
    meta = (
        {"error": error, "error_code": int(error_code or HTTPStatus.INTERNAL_SERVER_ERROR)}
        if error is not None
        else {
            "embedding_size": nbytes,
            "embedding_len": embedding_len,
            "embedding_dim": embedding_dim,
        }
    )
    async with rid_lock:
        self._rid_to_meta[req_id] = meta
        self._touch(req_id)
    cond = await _get_receive_condition(req_id)
    async with cond:
        cond.notify_all()


async def _publish_pipeline_error(req_id: str, error_msg: str, error_code: Optional[int] = None) -> bool:
    """Report a request error without letting reporting block cleanup."""
    try:
        await server_module.meta_registry.publish(req_id, 0, 0, 0, error=error_msg, error_code=error_code)
        return True
    except Exception:
        logger.exception("Failed to publish encoder error for req_id=%s", req_id)
        return False


async def execute_encode_pipeline(
    enc: MMEncoder,
    sched: Optional[EncoderScheduler],
    request: dict,
    *,
    send_sockets: Optional[List[zmq.Socket]] = None,
) -> Optional[dict]:
    """Run the shared HTTP/DP and Mooncake/ZMQ request lifecycle.

    Every backend publishes preprocess metadata. Mooncake has early consumers
    and keeps the result until follow-up /send calls complete. ZMQ has no early
    consumer: it waits for encode, sends the embedding, releases it, then returns.
    """
    if err := validate_encode_request(request):
        raise server_module.BadRequestError(err)
    req_id = request["req_id"]
    time_stats_json = request.pop("time_stats_json", None)
    time_stats = EncoderReqTimeStats()
    if time_stats_json:
        time_stats.decode_json(time_stats_json)
    request["enter_time"] = time.time()
    modality = Modality.from_str(request["modality"])
    modality_str = modality.name.lower()
    time_stats.modality = modality_str
    time_stats.set_metrics_collector(server_module.encoder_metrics_collector)
    backend = enc.transfer_backend

    if server_module.encoder_metrics_collector is not None:
        server_module.encoder_metrics_collector.inc_requests_received(
            modality=modality_str
        )

    time_stats.set_mm_encode_start_time()
    try:
        if sched is not None and modality in _BATCHABLE_MODALITIES:
            result = await sched.submit(request)
        elif send_sockets is not None:
            # Non-batched requests still own their collective dispatch order
            # directly; batched requests take this lock in _dispatch_group.
            # Locking direct dispatch together with the rank0 await keeps its
            # NCCL launch order matching the ZMQ dispatch order rank>0 sees.
            async with enc.encode_dispatch_lock:
                for socket in send_sockets:
                    sock_send(socket, wrap_as_pickle(request))
                result = await _run_dispatched_encode(enc, request, modality)
        else:
            result = await enc.encode(
                mm_items=request["mm_items"],
                modality=modality,
                req_id=request["req_id"],
                num_parts=request["num_parts"],
                part_idx=request["part_idx"],
                hashes=request.get("hashes"),
            )
    except asyncio.CancelledError:
        error_msg = "encoder request cancelled"
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        try:
            await asyncio.shield(enc.release_request(req_id))
        except Exception:
            logger.exception("Failed to release cancelled encoder request %s", req_id)
        _record_pipeline_result(modality, "error")
        raise
    except asyncio.TimeoutError:
        error_msg = "encoder batch timed out"
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        error_published = await _publish_pipeline_error(req_id, error_msg, HTTPStatus.GATEWAY_TIMEOUT)
        await _release_failed_request(
            enc,
            req_id,
            preserve_metadata=backend == "mooncake" and error_published,
        )
        _record_pipeline_result(modality, "error")
        raise
    except Exception as e:
        error_msg = _public_error_message(e)
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        error_published = await _publish_pipeline_error(req_id, error_msg, _http_status_for(e))
        await _release_failed_request(
            enc,
            req_id,
            preserve_metadata=backend == "mooncake" and error_published,
        )
        _record_pipeline_result(modality, "error")
        raise

    nbytes, embedding_len, embedding_dim, error_msg, error_code = result
    if error_msg:
        time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        error_published = await _publish_pipeline_error(req_id, error_msg, error_code)
        if backend == "mooncake":
            await _release_failed_request(
                enc,
                req_id,
                preserve_metadata=error_published,
            )
        else:
            try:
                await _push_embedding_to_prefill(
                    enc,
                    request,
                    background_url_send=True,
                )
            except Exception as send_err:
                logger.error(
                    f"Error-send failed for req_id={req_id}: {send_err}",
                    exc_info=True,
                )
                await _release_failed_request(enc, req_id)
        _record_pipeline_result(modality, "error")
        raise MMError(error_msg, code=error_code or HTTPStatus.INTERNAL_SERVER_ERROR)

    time_stats.set_mm_encode_end_time()
    try:
        # Publish the actual result for every backend. ZMQ does not consume this
        # early and removes it when its synchronous send releases the request.
        await server_module.meta_registry.publish(
            req_id, nbytes, embedding_len, embedding_dim
        )

        if backend == "mooncake":
            request.pop("mm_items", None)
            request.update(
                embedding_size=nbytes,
                embedding_len=embedding_len,
                embedding_dim=embedding_dim,
            )
            content = request
        else:
            await _push_embedding_to_prefill(enc, request)
            content = None
    except Exception as e:
        time_stats.trace_ctx.abort(abort_info={"reason": _public_error_message(e)})
        await enc.release_request(req_id)
        _record_pipeline_result(modality, "error")
        raise

    _record_pipeline_result(modality, "success")
    return content


async def _dp_worker_handle_request(
    enc: MMEncoder,
    sched: EncoderScheduler,
    send_sock,
    send_lock: asyncio.Lock,
    dp_rank: int,
    request: dict,
    dp_type: str,
) -> None:
    t0 = time.time()
    try:
        if dp_type in ("start_profile", "stop_profile"):
            content = await _dp_worker_handle_profile(enc, dp_rank, dp_type, request)
        elif dp_type == "health_encode":
            content = await _dp_worker_health_encode(enc)
        elif dp_type == "register_destinations":
            await enc.register_embedding_destinations(
                request["req_id"],
                request["receive_count"],
                [request["receive_url"]],
            )
            content = None
        elif dp_type == "wait_metadata":
            try:
                content = await server_module.meta_registry.wait(request["req_id"])
            except asyncio.TimeoutError as e:
                raise MMError(
                    "encode metadata not ready", code=HTTPStatus.GATEWAY_TIMEOUT
                ) from e
        elif dp_type == "send":
            req_id = request["req_id"]
            sent = await send_staged_embedding(
                enc,
                request,
                release_without_count=True,
            )
            if not sent:
                # Error envelope, not 200 + phantom count: the decoder must
                # fail fast instead of waiting for a ZMQ ack that never comes.
                raise MMError(
                    f"no staged embedding for /send req_id={req_id} (already released)"
                )
            content = None
        else:
            content = await execute_encode_pipeline(enc, sched, request)

        logger.info(
            f"MM-Encoder [dp_rank={dp_rank}] {dp_type} done: "
            f"req_id={request.get('req_id', '?')}, "
            f"modality={request.get('modality', 'image')}, "
            f"cost={(time.time() - t0) * 1000:.1f}ms"
        )
        envelope = {
            "req_id": request.get("req_id", ""),
            "_dp_type": dp_type,
            "content": content,
        }
        if dp_type == "send" and request.get("_dp_send_key") is not None:
            envelope["_dp_send_key"] = request["_dp_send_key"]
        if (
            dp_type == "register_destinations"
            and request.get("_dp_register_key") is not None
        ):
            envelope["_dp_register_key"] = request["_dp_register_key"]
        if dp_type == "wait_metadata" and request.get("_dp_metadata_key") is not None:
            envelope["_dp_metadata_key"] = request["_dp_metadata_key"]
    except Exception as e:
        logger.error(
            f"DP worker {dp_rank} error on {dp_type} "
            f"req_id={request.get('req_id', '?')}: {e}",
            exc_info=True,
        )
        # Only MMError carries an HTTP status in this protocol. Third-party
        # exceptions may expose a callable ``code`` attribute (for example
        # gRPC errors), which must not make error reporting fail a second time.
        err_code = _http_status_for(e)
        envelope = {
            "req_id": request.get("req_id", ""),
            "_dp_type": dp_type,
            "content": None,
            "_error": _public_error_message(e),
            "_error_type": type(e).__name__,
            "_error_code": err_code,
        }
        if dp_type == "send" and request.get("_dp_send_key") is not None:
            envelope["_dp_send_key"] = request["_dp_send_key"]
        if (
            dp_type == "register_destinations"
            and request.get("_dp_register_key") is not None
        ):
            envelope["_dp_register_key"] = request["_dp_register_key"]
        if dp_type == "wait_metadata" and request.get("_dp_metadata_key") is not None:
            envelope["_dp_metadata_key"] = request["_dp_metadata_key"]

    # pyzmq async send isn't safe for concurrent senders.
    try:
        async with send_lock:
            await async_sock_send(send_sock, wrap_as_pickle(envelope))
    except Exception:
        logger.error(
            f"DP worker {dp_rank} failed to send envelope for "
            f"req_id={request.get('req_id', '?')}",
            exc_info=True,
        )


async def handle_encode_request(request: dict):
    if err := validate_encode_request(request):
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={
                "status": "error",
                "message": err,
                "req_id": request.get("req_id"),
            },
        )
    req_id = request["req_id"]
    start_time = time.monotonic()
    time_stats_json = request.pop("time_stats_json", None)
    if dp_dispatcher is not None:
        if time_stats_json:
            request = dict(request)
            request["time_stats_json"] = time_stats_json
        try:
            result = await dp_dispatcher.dispatch(request)
        except MMError as e:
            # Surface MMError.code (503 when all workers dead) instead of
            # FastAPI's default 500.
            logger.error(f"DP dispatch refused req_id={req_id}: {e}")
            return ORJSONResponse(
                status_code=int(e.code),
                content={"status": "error", "message": str(e), "req_id": req_id},
            )
        if result.get("_error"):
            error_type = result.get("_error_type", "")
            # `or` (not `dict.get(key, default)`) so explicit None falls back too.
            status_code = result.get("_error_code") or (
                HTTPStatus.BAD_REQUEST
                if error_type in ("ValueError", "UnidentifiedImageError", "NotImplementedError")
                else HTTPStatus.INTERNAL_SERVER_ERROR
            )
            logger.error(f"DP worker error for req_id={req_id}: {result['_error']}")
            return ORJSONResponse(
                status_code=status_code,
                content={
                    "status": "error",
                    "message": result["_error"],
                    "req_id": req_id,
                },
            )
        elapsed = time.monotonic() - start_time
        logger.info(
            f"[{req_id}] /encode completed in {elapsed:.3f}s, "
            f"modality={request.get('modality', 'image')}"
        )
        content = result.get("content")
        return ORJSONResponse(content=content)

    try:
        if time_stats_json:
            request["time_stats_json"] = time_stats_json
        content = await execute_encode_pipeline(
            encoder,
            encoder_scheduler,
            request,
            send_sockets=send_sockets,
        )
        elapsed = time.monotonic() - start_time
        logger.info(
            f"[{req_id}] /encode completed in {elapsed:.3f}s, "
            f"modality={request.get('modality', 'image')}"
        )
        return ORJSONResponse(content=content)
    except asyncio.TimeoutError:
        return ORJSONResponse(
            status_code=HTTPStatus.GATEWAY_TIMEOUT,
            content={
                "status": "error",
                "message": "encoder batch timed out",
                "req_id": req_id,
            },
        )
    except MMError as e:
        return ORJSONResponse(
            status_code=int(e.code),
            content={"status": "error", "message": str(e), "req_id": req_id},
        )
    except CLIENT_MEDIA_EXCEPTIONS as e:
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"status": "error", "message": str(e), "req_id": req_id},
        )
    except Exception:
        logger.exception("Unexpected error in encoder logic for req_id=%s", req_id)
        return ORJSONResponse(
            status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
            content={
                "status": "error",
                "message": ENCODER_INTERNAL_ERROR,
                "req_id": req_id,
            },
        )


async def handle_scheduler_receive_meta_data(request: dict):
    """Decoder pull endpoint for the per-part encode metadata. Blocks until the
    encode publishes its sizes, so a pull that beats the encode simply waits."""
    req_id = request.get("req_id")
    part_idx = request.get("part_idx")
    if not isinstance(req_id, str) or not req_id:
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"status": "error", "message": "missing or invalid req_id", "req_id": req_id},
        )
    if not isinstance(part_idx, int) or isinstance(part_idx, bool) or part_idx < 0:
        return ORJSONResponse(
            status_code=HTTPStatus.BAD_REQUEST,
            content={"status": "error", "message": "missing or invalid part_idx", "req_id": req_id},
        )
    if dp_dispatcher is not None:
        try:
            result = await dp_dispatcher.dispatch_wait_metadata(request)
        except MMError as e:
            return ORJSONResponse(
                status_code=int(e.code),
                content={"status": "error", "message": str(e), "req_id": req_id},
            )
        if result.get("_error"):
            return ORJSONResponse(
                status_code=result.get("_error_code")
                or int(HTTPStatus.INTERNAL_SERVER_ERROR),
                content={
                    "status": "error",
                    "message": result["_error"],
                    "req_id": req_id,
                },
            )
        meta = result.get("content")
    else:
        try:
            meta = await server_module.meta_registry.wait(req_id)
        except asyncio.TimeoutError:
            logger.error(f"[{req_id}] /scheduler_receive_meta_data timed out")
            return ORJSONResponse(
                status_code=HTTPStatus.GATEWAY_TIMEOUT,
                content={
                    "status": "error",
                    "message": "encode metadata not ready",
                    "req_id": req_id,
                },
            )
    if meta is None or meta.get("error") is not None:
        message = meta["error"] if meta else "encode metadata missing"
        return ORJSONResponse(
            status_code=(meta.get("error_code") if meta else None) or HTTPStatus.INTERNAL_SERVER_ERROR,
            content={"status": "error", "message": message, "req_id": req_id},
        )
    return ORJSONResponse(
        content={
            "req_id": req_id,
            "part_idx": part_idx,
            "embedding_size": meta["embedding_size"],
            "embedding_len": meta["embedding_len"],
            "embedding_dim": meta["embedding_dim"],
        }
    )
