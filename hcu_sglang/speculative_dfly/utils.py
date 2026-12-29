import torch
import triton
import triton.language as tl


@triton.jit
def _build_draft_topk_kernel(
    state_topk,
    req_pool_indices,
    verify_slots,
    out_rows,
    out_counts,
    state_layer_stride,
    state_req_stride,
    out_layer_stride,
    out_row_stride,
    WIDTH: tl.constexpr,
    TARGET_TOPK: tl.constexpr,
    BLOCK_WIDTH: tl.constexpr,
):
    req_row = tl.program_id(0)
    layer = tl.program_id(1)
    req = tl.load(req_pool_indices + req_row).to(tl.int64)
    cols = tl.arange(0, TARGET_TOPK)
    history = tl.load(
        state_topk + layer * state_layer_stride + req * state_req_stride + cols
    )
    valid = history >= 0
    packed = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    num_valid = tl.sum(valid.to(tl.int32), axis=0)
    block = tl.arange(0, BLOCK_WIDTH)
    slots = tl.load(
        verify_slots + req_row * WIDTH + block, mask=block < WIDTH, other=-1
    ).to(tl.int32)
    for j in tl.static_range(WIDTH):
        row = req_row * WIDTH + j
        base = out_rows + layer * out_layer_stride + row * out_row_stride
        tl.store(base + packed, history, mask=valid)
        tl.store(base + num_valid + block, slots, mask=block <= j)
        if layer == 0:
            tl.store(out_counts + row, num_valid + j + 1)


def build_draft_topk(
    *,
    state_topk: torch.Tensor,
    req_pool_indices: torch.Tensor,
    verify_slots: torch.Tensor,
    out_rows: torch.Tensor,
    out_counts: torch.Tensor,
) -> None:
    bs, width = verify_slots.shape
    layers, _, target_topk = state_topk.shape
    rows = out_rows[:, : bs * width]
    rows.fill_(-1)
    _build_draft_topk_kernel[(bs, layers)](
        state_topk,
        req_pool_indices,
        verify_slots,
        out_rows,
        out_counts,
        state_topk.stride(0),
        state_topk.stride(1),
        out_rows.stride(0),
        out_rows.stride(1),
        WIDTH=width,
        TARGET_TOPK=target_topk,
        BLOCK_WIDTH=triton.next_power_of_2(width),
    )


class DFlyVerification:
    def __init__(self, size, width, device):
        self.maximum = self.width = width
        self.budget = -1
        self.trace = False
        self.costs = None
        self.device = device
        self.slope = torch.tensor(0.5, dtype=torch.float32, device=device)
        self.bias = torch.full((width - 1,), -0.2, dtype=torch.float32, device=device)
        self.stats = torch.zeros((6, width - 1), dtype=torch.float32, device=device)
        self.rounds = 0
        self.prob = torch.full((size, width - 1), 1.0, device=device)
        self.positions = torch.arange(width - 1, device=device)
        self.current = None

    def configure(self, budget, trace, costs, rows):
        import json
        if budget < -1:
            raise ValueError("DFLY AV budget must be -1 or nonnegative")
        self.budget = budget
        self.trace = trace
        self.rows = rows
        if costs:
            curves = json.loads(costs)
            self.costs = tuple(torch.as_tensor(curves[k], dtype=torch.float32, device=self.device)
                               for k in ("draft", "verify"))
            for curve in self.costs:
                if (curve.ndim != 1 or len(curve) < 2 or not torch.isfinite(curve).all()
                        or (curve[1:] <= 0).any()):
                    raise ValueError("DFLY AV needs finite positive costs indexed by count")

    def reset(self, req):
        self.prob[req] = 1.0

    def predict(self, req):
        q = self.current[:len(req)]
        self.feature = torch.logit(q.clamp(0, 1)).clamp(-40, 40)
        self.pred = torch.sigmoid(self.slope * self.feature + self.bias)
        return self.pred

    @staticmethod
    def allocate(probs, capacities, budget):
        steps = torch.arange(probs.shape[1], device=probs.device)
        valid = steps[None, :] < capacities[:, None]
        scores = probs.cumprod(1).masked_fill(~valid, -1)
        order = scores.flatten().argsort(descending=True, stable=True)
        ranks = torch.empty_like(order)
        ranks.scatter_(0, order, torch.arange(order.numel(), device=order.device))
        return ((ranks.view_as(probs) < budget) & valid).sum(1, dtype=torch.int32)

    def choose(self, previous, capacities):
        n = (capacities > 0).sum()
        maximum = capacities.sum()
        if self.budget >= 0:
            return maximum.clamp_max(self.budget)
        if self.costs is None:
            return maximum
        draft, verify = self.costs
        steps = torch.arange(previous.shape[1], device=previous.device)
        valid = steps[None, :] < capacities[:, None]
        gains = previous.cumprod(1).masked_fill(~valid, 0).flatten().sort(descending=True).values
        gains = torch.cat((gains.new_zeros(1), gains.cumsum(0)))
        slots = torch.arange(gains.numel(), device=gains.device)
        total = n + slots
        covered = (n < len(draft)) & (n + maximum < len(verify))
        cost = draft.gather(0, n.clamp_max(len(draft)-1).view(1)) + verify[total.clamp_max(len(verify)-1)]
        score = (n + gains) / cost.clamp_min(1e-9)
        best = score.masked_fill(slots > maximum, -1).argmax()
        return torch.where(covered, best, maximum)

    def distribute(self, req, group, dp_rank, dp_size, force=False):
        count = 0 if req is None else len(req)
        k = self.maximum - 1
        packet = torch.zeros((self.rows, 2*k+2), device=self.device)
        if count:
            packet[:count, 0] = k
            packet[:count, 1] = force
            packet[:count, 2:k+2] = self.prob[req]
            packet[:count, k+2:] = self.predict(req)
        if group.world_size > 1:
            gathered = packet.new_empty((group.world_size*self.rows, packet.shape[1]))
            torch.distributed.all_gather_into_tensor(gathered, packet, group=group.device_group)
            packet = gathered.view(dp_size, -1, *packet.shape)[:, 0].reshape(-1, packet.shape[1])
        caps = packet[:, 0].int()
        budget = self.choose(packet[:, 2:k+2], caps)
        current = packet[:, k+2:]
        full = packet[:, 1].any() | (~torch.isfinite(current)).any()
        budget = torch.where(full, caps.sum(), budget)
        admitted = self.allocate(current.nan_to_num(), caps, budget)
        start = dp_rank*self.rows
        self.current = None
        return admitted[start:start+count]

    @staticmethod
    def limit(candidates, correct, bonus, admitted):
        accepted = torch.minimum(correct, admitted.to(correct.dtype))
        index = (accepted.long()+1).clamp_max(candidates.shape[1]-1)
        boundary = candidates.gather(1, index[:, None]).flatten()
        return accepted, torch.where(accepted < correct, boundary.to(bonus.dtype), bonus)

    def refit(self):
        xx, cross, weight, gx, gb, n = self.stats
        diagonal = weight + 1e-3
        numerator = gx.sum() - (cross * gb / diagonal).sum()
        curvature = xx.sum() + 1e-3 - (cross.square() / diagonal).sum()
        total = n.sum()
        delta = numerator / curvature * (total / (total + 50))
        delta = torch.where(torch.isfinite(delta) & (self.slope + delta >= 0), delta, 0.)
        shift = (gb - cross * delta) / diagonal * (n / (n + 50))
        self.bias.add_(torch.where(torch.isfinite(shift), shift, 0.))
        self.slope.add_(delta)
        self.stats.zero_()

    def observe(self, req, correct, valid, admitted):
        feature, pred = self.feature, self.pred
        pos = self.positions
        exposed = (valid[:, None] & (pos < admitted[:, None]) &
                   (pos <= correct[:, None]) & torch.isfinite(feature))
        pred = pred.nan_to_num()
        weight = torch.where(exposed, pred * (1 - pred), 0.)
        error = torch.where(exposed, (pos < correct[:, None]).float() - pred, 0.)
        x = torch.where(exposed, feature, 0.)
        terms = torch.stack((weight * x.square(), weight * x, weight, error * x, error, exposed.float()))
        self.stats.add_(terms.sum(1))
        prior = self.prob[req]
        self.prob[req] = torch.where(valid[:, None] & torch.isfinite(feature), pred, prior)
        self.rounds += 1
        if self.rounds % 100 == 0:
            self.refit()


class AdaptiveDraft:
    def __init__(self, size, width, device, *, ngram_enabled=True, ar_enabled=True):
        self.ngram_enabled = ngram_enabled
        self.ar_enabled = ar_enabled
        if ngram_enabled:
            self.history = torch.full((size, 5), -1, dtype=torch.long, device=device)
            self.prediction = torch.full((size, width - 1), -1, dtype=torch.long, device=device)
            self.columns = torch.arange(5, device=device)
            self.offsets = torch.arange(width - 1, device=device)
        if ar_enabled:
            self.zeros = torch.zeros(size, dtype=torch.int32, device=device)
            self.remaining = torch.zeros_like(self.zeros)

    def reset(self, req):
        if self.ngram_enabled:
            self.history[req] = -1
            self.prediction[req] = -1
        if self.ar_enabled:
            self.zeros[req] = 0
            self.remaining[req] = 0

    def propose(self, req, drafts):
        if not self.ngram_enabled:
            return drafts
        prediction = self.prediction[req, :drafts.shape[1]]
        return torch.where(prediction >= 0, prediction.to(drafts.dtype), drafts)

    def advance(self, req, candidates, correct, bonus, *, ar=False):
        if ar and not self.ar_enabled:
            raise RuntimeError("DFLY AR fallback is disabled")
        if self.ar_enabled:
            if ar:
                budget = (self.remaining[req] - 1).clamp_min(0)
                self.zeros[req] = 0
            else:
                misses = torch.where(correct == 0, (self.zeros[req] + 1).clamp_max(3), 0)
                self.zeros[req] = misses
                budget = torch.where(misses >= 3, 8, 0).int()
            if not self.ngram_enabled:
                self.remaining[req] = budget
                return
        inputs = torch.cat((self.history[req], candidates), dim=1)
        history = inputs.gather(1, self.columns + correct.long()[:, None] + 1)
        self.history[req] = history
        tail = torch.cat((history, bonus[:, None]), dim=1)
        a, b, c, d, e, f = tail.unbind(1)
        pair = (c >= 0) & (c == e) & (d == f)
        triple = (a >= 0) & (a == d) & (b == e) & (c == f)
        period = torch.where(pair, 2, 3)[:, None]
        proposal = tail.gather(1, 6 - period + self.offsets % period)
        active = pair | triple
        if not ar:
            previous = self.prediction[req, 0] >= 0
            active = active & (previous ^ (correct == 0))
        self.prediction[req] = torch.where(active[:, None], proposal, -1)
        if self.ar_enabled:
            self.remaining[req] = torch.where(active, 0, budget)


class DFlyRequestState:
    def __init__(
        self,
        *,
        pool_size: int,
        hidden_size: int,
        num_layers: int,
        target_topk: int,
        dtype: torch.dtype,
        device: torch.device,
        repeat_fallback: bool = False,
        adaptive_width: int = 0,
        ngram_enabled: bool = True,
        ar_enabled: bool = True,
    ):
        self.verification = None
        self.adaptive = None
        if adaptive_width and (ngram_enabled or ar_enabled):
            self.adaptive = AdaptiveDraft(
                pool_size, adaptive_width, device, ngram_enabled=ngram_enabled, ar_enabled=ar_enabled
            )
        self.repeat_streak = torch.zeros(pool_size, dtype=torch.int32, device=device) if repeat_fallback else None
        self.hidden = torch.zeros((pool_size, hidden_size), dtype=dtype, device=device)
        self.topk = torch.full(
            (num_layers, pool_size, target_topk), -1, dtype=torch.int32, device=device
        )

    def write(
        self,
        *,
        req_pool_indices: torch.Tensor,
        hidden: torch.Tensor,
        topk: torch.Tensor,
        preserve_adaptive: bool = False,
    ) -> None:
        if self.verification is not None and not preserve_adaptive:
            self.verification.reset(req_pool_indices)
        if self.adaptive is not None and not preserve_adaptive:
            self.adaptive.reset(req_pool_indices)
        if self.repeat_streak is not None:
            self.repeat_streak[req_pool_indices] = 0
        self.hidden[req_pool_indices] = hidden
        self.topk[:, req_pool_indices] = topk


    def repeat_candidates(self, req, seed, drafts):
        active = self.repeat_streak[req] >= 3
        return torch.where(active[:, None], seed.to(drafts.dtype), drafts)

    def next_streak(self, req, candidates, correct, bonus):
        prior = self.repeat_streak[req]
        matched = torch.where(prior >= 3, correct == candidates.shape[1] - 1, correct == 0)
        matched = matched & (candidates[:, 0] == bonus)
        return torch.where(matched, (prior + 1).clamp_max(3), 0)


def commit_accept(candidates, accept_len, bonus_tokens):
    """The committed block: drafted tokens shifted left, the bonus at the accept
    boundary. Returns it with the commit lengths."""
    out_tokens = torch.empty_like(candidates, dtype=torch.int64)
    out_tokens[:, :-1].copy_(candidates[:, 1:])
    out_tokens[:, -1].fill_(0)
    out_tokens.scatter_(1, accept_len.to(torch.int64)[:, None], bonus_tokens[:, None])
    return out_tokens, accept_len.to(torch.int32) + 1


class DFlyLogicalTopkCapture:
    def __init__(self, output):
        self.output = output

    def record(self, layer_id, indices, forward_batch):
        from sglang.srt.model_executor.forward_context import get_attn_backend
        mode = forward_batch.forward_mode
        backend = get_attn_backend()
        metadata = backend.forward_metadata
        if mode.is_target_verify():
            selected = indices
        elif mode.is_extend():
            last = forward_batch.extend_seq_lens.to(torch.int64).cumsum(0) - 1
            selected = indices[last]
        elif mode.is_decode():
            selected = indices
        else:
            return
        if getattr(backend, "use_fused_topk", False):
            physical = backend.prepare_mtp_seed_indices(selected, mode)
            self.output[:selected.shape[0]].copy_(physical.masked_fill(selected < 0, -1))
            return
        table = metadata.page_table_1[:selected.shape[0]]
        _capture_physical_topk_kernel[(selected.shape[0], triton.cdiv(selected.shape[1], 256))](
            selected, table, self.output,
            selected.stride(0), selected.stride(1),
            table.stride(0), table.stride(1), self.output.stride(0),
            NUM_COLS=selected.shape[1], TABLE_COLS=table.shape[1], BLOCK=256,
        )


@triton.jit
def _capture_physical_topk_kernel(
    indices, table, output, index_row_stride, index_col_stride,
    table_row_stride, table_col_stride, output_row_stride,
    NUM_COLS: tl.constexpr, TABLE_COLS: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    logical = tl.load(indices + row * index_row_stride + col * index_col_stride,
                      mask=col < NUM_COLS, other=-1)
    valid = (col < NUM_COLS) & (logical >= 0) & (logical < TABLE_COLS)
    physical = tl.load(table + row * table_row_stride + logical * table_col_stride,
                       mask=valid, other=-1)
    tl.store(output + row * output_row_stride + col, physical, mask=col < NUM_COLS)
