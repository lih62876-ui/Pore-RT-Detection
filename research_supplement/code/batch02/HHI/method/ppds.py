"""Training-only PPDS on post-MLCE tensors. Never part of the inference graph."""
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align

CONFIG=dict(margin=.5,rank_weight=.5,lambda_ppds=.1,roi_side_over_major=1.5,
            output_size=7,aligned=True,sampling_ratio=2,stride=4,
            loss_reduction='one paired batch per linked slot, mean BCE over two members',
            gradient_measurement='first, middle and last valid paired batch; all trainable backbone parameters including MLCE, before gradient clipping')

class PPDS(nn.Sequential):
    def __init__(self):
        super().__init__(nn.Conv2d(64,32,3,padding=1,bias=False),nn.GroupNorm(8,32),nn.SiLU(),
                         nn.Conv2d(32,16,3,padding=1),nn.SiLU(),nn.Conv2d(16,4,1),nn.Flatten(),nn.Linear(4*7*7,1))

def create(seed,device,optimizer):
    # Allocate only in H; optimizer has the two unchanged E1 groups plus the private head.
    st=torch.get_rng_state().clone()
    cu=torch.cuda.get_rng_state().clone() if torch.device(device).type=='cuda' else None
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        head=PPDS().to(device)
    if not torch.equal(st,torch.get_rng_state()) or (cu is not None and not torch.equal(cu,torch.cuda.get_rng_state())):
        raise RuntimeError('PPDS initialization changed detector random stream')
    optimizer.add_param_group(dict(params=head.parameters(),lr=1e-4,weight_decay=1e-4))
    return head

def loss(head,feature,link):
    if feature.shape[1:]!=(64,96,96):raise ValueError('Expected post-MLCE B x 64 x 96 x 96')
    idx=link['d'],link['w']
    roi=feature.new_tensor([[i,*link['roi']] for i in idx])
    local=roi_align(feature,roi,output_size=CONFIG['output_size'],spatial_scale=.25,
                    sampling_ratio=CONFIG['sampling_ratio'],aligned=True)
    z=head(local).reshape(2)
    # Neither coordinates, GT length, condition nor target values enter the head.
    cls=F.binary_cross_entropy_with_logits(z,z.new_tensor([1.,0.]))
    rank=F.softplus(CONFIG['margin']-(z[0]-z[1]))
    raw=cls+CONFIG['rank_weight']*rank
    weighted=CONFIG['lambda_ppds']*raw
    ze=z.detach()
    return weighted,dict(ppds_cls=cls.detach(),ppds_rank=rank.detach(),ppds_loss=raw.detach(),
                         ppds_accuracy=((ze[0]>0).float()+(ze[1]<=0).float())*.5,
                         ppds_order_accuracy=(ze[0]>ze[1]).float(),double_logit=ze[0],wide_logit=ze[1])

def compare_gradients(det,aux,model):
    shared=[p for p in model.backbone.parameters() if p.requires_grad]
    mlce={id(p) for p in model.backbone.mlce.parameters()}
    def grads(loss):
        return torch.autograd.grad(loss,shared,retain_graph=True,allow_unused=True)
    d,a=grads(det),grads(aux)
    def norm(g,sub=None):
        ns=[v.detach().float().norm() for p,v in zip(shared,g) if v is not None and
            (sub is None or (id(p) in mlce)==sub)]
        return torch.stack(ns).norm() if ns else det.new_zeros(())
    nd,na=norm(d),norm(a)
    dot=sum((u.detach().float()*v.detach().float()).sum() for u,v in zip(d,a) if u is not None and v is not None)
    return dict(det_grad=nd,aux_grad=na,grad_ratio=na/nd.clamp_min(1e-20),
                grad_cosine=dot/(na*nd).clamp_min(1e-20),aux_mlce_grad=norm(a,True),aux_base_grad=norm(a,False))
