import torch, hashlib, math, statistics, time

def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def capture_tensors(output, key=""):
    if torch.is_tensor(output):
        return {key:output.detach().cpu().clone()}
    found = {}
    if isinstance(output,dict):
        for k,v in output.items():
            found.update(capture_tensors(v, key+"/"+str(k)))
    elif isinstance(output,(tuple,list)):
        for i,v in enumerate(output):
            found.update(capture_tensors(v,key+"/"+str(i)))
    return found


def synchronize(device):
    if device=="cuda":
        torch.cuda.synchronize()


def mib(device):
    return torch.cuda.max_memory_allocated()/2**20 if device=="cuda" else None


def module_extra_flops(shape):
    # Direct naive arithmetic equivalents per spatial map including valid clipped windows.
    _, c, h, w = shape
    def axis(n,k):
        radius=k//2
        return sum(min(n, i+radius+1)-max(0,i-radius) for i in range(n))
    pool = sum(2*c*axis(h,k)*axis(w,k) for k in (3,5,7))
    spatial = h*w
    conv = 2*spatial*(3*c*16+16*c+c)
    # F^2 once. Per scale: mu^2,subtract,max,+epsilon,rsqrt,subtract,multiply,clip(low/high).
    # Gate bias and sigmoid treated as one op each; fusion ReLU, gate/alpha mul and residual add.
    elt = c*spatial*(1+3*9+3) + spatial*(2+16)
    return dict(pool=int(pool),conv=int(conv),elementwise=int(elt),total=int(pool+conv+elt))


def bench(model,img,device):
    with torch.inference_mode():
        for _ in range(4):
            model(img)
        synchronize(device)
        if device=="cuda":
            torch.cuda.reset_peak_memory_stats()
        samples=[]
        for _ in range(15 if device=="cuda" else 5):
            synchronize(device)
            begin=time.perf_counter()
            model(img)
            synchronize(device)
            samples.append(1000*(time.perf_counter()-begin))
        peak=mib(device)
        counters={"macs":0}
        def count(mod,inputs,out):
            operations = mod.in_features if isinstance(mod,torch.nn.Linear) else mod.weight[0].numel()
            counters["macs"] += out.numel()*operations
        handles=[m.register_forward_hook(count) for m in model.modules() if isinstance(m,(torch.nn.Conv2d,torch.nn.Linear))]
        try:
            from torch.utils.flop_counter import FlopCounterMode
            with FlopCounterMode(display=False) as profile:
                model(img)
        finally:
            for h in handles:h.remove()
    return dict(conv_linear_macs=counters["macs"],torch_registered_flops=profile.get_total_flops(),
                latency_ms=statistics.median(samples),latency_ms_samples=samples,peak_inference_mib=peak)


