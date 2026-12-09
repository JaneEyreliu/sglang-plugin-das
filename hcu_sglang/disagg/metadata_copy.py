from dataclasses import dataclass

import torch


@dataclass
class PendingPageIndices:
    host: torch.Tensor
    event: object
    dtype: object = None

    def __len__(self):
        return self.host.numel()

    def ready(self):
        return self.event.query()

    def resolve(self):
        if not self.ready():
            raise RuntimeError("PD page indices are not ready")
        result = self.host.numpy()
        return result if self.dtype is None else result.astype(self.dtype, copy=False)


def enqueue_page_indices(kv_indices, page_size, dtype=None):
    pages = kv_indices[::page_size] // page_size
    if not pages.is_cuda:
        result = pages.numpy()
        return result if dtype is None else result.astype(dtype, copy=False)
    host = torch.empty(pages.shape, dtype=pages.dtype, device="cpu", pin_memory=True)
    host.copy_(pages, non_blocking=True)
    stream = torch.cuda.current_stream(pages.device)
    pages.record_stream(stream)
    event = torch.cuda.Event()
    event.record(stream)
    return PendingPageIndices(host, event, dtype)


def metadata_ready(page_indices, state_indices):
    return all(
        not isinstance(value, PendingPageIndices) or value.ready()
        for value in [page_indices, *(state_indices or [])]
    )


def resolve_metadata(page_indices, state_indices):
    def resolve(value):
        return value.resolve() if isinstance(value, PendingPageIndices) else value

    return resolve(page_indices), (
        [resolve(value) for value in state_indices] if state_indices is not None else None
    )


def flush_pending_metadata(queue):
    pending = getattr(queue, "_pending_page_metadata", [])
    remaining = []
    queue._pending_page_metadata = remaining
    for receiver, room, decode_req, page_size, pages, states, kwargs in pending:
        if (
            decode_req.kv_receiver is not receiver
            or decode_req.req.bootstrap_room != room
            or decode_req.req.finished_reason is not None
            or decode_req.req.rid in getattr(
                queue.transfer_queue, "locally_aborted_rids", set()
            )
        ):
            continue
        if not metadata_ready(pages, states):
            remaining.append((receiver, room, decode_req, page_size, pages, states, kwargs))
            continue
        pages, states = resolve_metadata(pages, states)
        queue._send_kv_metadata(
            decode_req, None, page_size, states, _page_indices=pages, **kwargs
        )
