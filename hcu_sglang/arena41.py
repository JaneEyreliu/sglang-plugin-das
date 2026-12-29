import ctypes as c
from pathlib import Path
import torch
P=c.c_void_p
import os,atexit
from collections import deque
def load_kernel(bits):
    if bits not in (0,2,4,6,8,10,12,14,16,18,20,22,32,34,36,38):raise ValueError(bits)
    return c.CDLL(str(Path(__file__).resolve().with_name(f'libarena41_{bits}.so')))
caps={i:14336 for i in (0,1,5,9,13,17,21,25,29,33,37,41)}
class Args(c.Structure):
    _fields_=[(a,P) for a in 'state tmp x tokens loc scratch lens real rid index host kv out stats'.split()]+[(a,c.c_int) for a in 'rows cap length xs ys hs ds nreq nd nh li'.split()]
class Pool:
    def __init__(self,n,device,ids=tuple(caps),bits=None,defer=False):
        bits=int(os.getenv('HS41_BITS','0')) if bits is None else bits
        self.lib=lib=load_kernel(bits)
        self.bits=bits
        self.defer=defer
        self.pending=deque()
        self.available=deque()
        self.serial=0
        if defer:
            for _ in range(32):
                self.available.append((torch.empty((len(ids),9),pin_memory=True,dtype=torch.int32),torch.cuda.Event()))
            atexit.register(self.flush)
        self.n=n
        self.ids={k:i for i,k in enumerate(ids)}
        self.disk=torch.empty((len(ids),n,lib.disk_size()//4),device=device,dtype=torch.int32)
        self.temp=torch.zeros((n,lib.temp_size()//4),device=device,dtype=torch.int32)
        self.stats=torch.zeros((len(ids),n,9),device=device,dtype=torch.int32)
        self.template=torch.zeros(lib.disk_size()//4,device=device,dtype=torch.int32)
        self.template[:14336].fill_(-1)
        self.pointers={}
        self.shapes=set()
        print('[HS ARENA] pool',n,self.disk.shape,self.temp.shape,flush=True)
    def reset(self,r):
        if self.defer:self.flush(False)
        self.disk[:,r].copy_(self.template)
        self.stats[:,r].zero_()
        self.stats[:,r,7].fill_(1)
    def release(self,r):
        if self.defer:
            self.flush(False)
            if not self.available:self.flush(True)
            h,e=self.available.popleft()
            # Snapshot before the slot may be reassigned, on the stream owning the release.
            h.copy_(self.stats[:,r],non_blocking=True)
            e.record(torch.cuda.current_stream(self.stats.device))
            self.pending.append((self.serial,r,h,e))
            self.serial+=1
            self.stats[:,r].zero_()
            return
        z=self.stats[:,r,:7].sum(0).tolist()
        masked=int(self.stats[:,r,8].sum())
        self.stats[:,r].zero_()
        self.report(r,z,masked)
    def flush(self,wait=True):
        while self.pending:
            num,r,h,e=self.pending[0]
            if not wait and not e.query():break
            if wait:e.synchronize()
            self.pending.popleft()
            values=h.sum(0).tolist()
            self.report(r,values[:7],values[8])
            self.available.append((h,e))
    def report(self,r,z,masked):
        if z[0] or z[2] or z[5] or z[6]:
            print('[HS ARENA] released',r,z,'absent',masked,flush=True)
        if z[5] or z[6]:print('[HS ARENA] INVALID',r,z,flush=True)
    def send(self,lid,x,tokens,index,loc,host,kv,out,ids,lens,scratch,real,mode):
        lib=self.lib
        assert host.size(0)<2**31 and kv.size(0)<2**31
        stream=torch.cuda.current_stream(x.device).cuda_stream
        # A graph runner can capture on a different stream than eager warmup.
        # The caller owns the stream order across replay and retirement.
        i=self.ids[lid];b,rows,k=x.shape
        assert rows in (1,7) and k==2048 and b<=self.n and real.dtype==torch.int32
        assert all(t.dtype==torch.int32 for t in (x,tokens,loc,out,lens,scratch))
        assert ids.dtype==index.dtype==torch.int64 and ids.is_contiguous() and lens.is_contiguous()
        assert x.stride(-1)==1 and out.stride(-1)==1 and (rows==1 or x.stride(1)==out.stride(1)==k)
        assert tokens.stride(0)==loc.stride(0)==8256 and scratch.stride(0)==6144
        assert index.is_contiguous() and index.shape[1]<=278528
        assert host.stride(0)*host.element_size()==656 and kv.stride(0)*kv.element_size()==656,(host.shape,kv.shape)
        hp=host.data_ptr()
        if hp not in self.pointers:
            src=P()
            code=lib.host_ptr(P(hp),c.byref(src))
            if code or not src.value:raise RuntimeError(f'Host mapping {code} {host.shape}')
            self.pointers[hp]=src.value
        sig=(mode,rows)
        if sig not in self.shapes:
            self.shapes.add(sig)
            print('[HS ARENA] dispatch',mode,lid,rows,x.shape,host.shape,kv.shape,index.shape,flush=True)
        params=Args(*[t.data_ptr() for t in (self.disk[i],self.temp,x,tokens,loc,scratch,lens,real,ids,index)],self.pointers[hp],kv.data_ptr(),out.data_ptr(),self.stats[i].data_ptr(),rows,14336,rows*k,x.stride(0),out.stride(0),index.size(1),tokens.stride(0),self.n,kv.size(0),host.size(0),lid)
        code=lib.issue(c.byref(params),b,int(mode=='audit'),P(stream))
        if code:raise RuntimeError(f'HIP {code}')

def attach(owner,n,device,layout):
    if layout not in ("repair","v4","mix"):raise ValueError(layout)
    fallback={"repair":set(caps),"v4":set(),"mix":{0,1,5,9,37}}[layout]
    ids=tuple(i for i in caps if i not in fallback)
    if ids:
        owner._pool41=Pool(n,device,ids,defer=os.getenv("HS41_DEFER")=="1")
    for lid in caps:
        policy=owner.states[lid].cache_policy
        if lid in fallback:policy._repair41=True
        else:policy._arena41=owner._pool41
    print("[HS41] static",layout,ids,sorted(fallback),os.getenv("HS41_BITS","0"),flush=True)
