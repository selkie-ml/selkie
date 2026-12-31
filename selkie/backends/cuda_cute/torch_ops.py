"""Optional PyTorch primitives for masked partitions and tiled cross entropy."""


def __getattr__(name):
    if name != "Partition":
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    import torch

    class Partition(torch.autograd.Function):
        """Return probabilities and log mass, saving only P for both adjoints."""

        @staticmethod
        def forward(ctx,scores,mask):
            masked = scores.masked_fill(~mask,-torch.inf)
            peak = masked.amax(-1,True)
            live = peak!=-torch.inf
            exp = masked.sub_(peak.masked_fill(~live,0.)).exp_()
            mass = exp.sum(-1,True).masked_fill_(~live,1.)
            prob = exp.div_(mass)
            ctx.save_for_backward(prob)
            return prob,(peak+mass.log()).squeeze(-1)

        @staticmethod
        def backward(ctx,dp,dl):
            prob, = ctx.saved_tensors
            grad = torch.ops.aten._softmax_backward_data(dp,prob,-1,prob.dtype)
            return grad.addcmul_(prob,dl.unsqueeze(-1)),None

    globals()["Partition"] = Partition
    return Partition


def tiled_ce(linear,tile,tile_vjp=None,launch=None):
    import torch

    class CE(torch.autograd.Function):
        @staticmethod
        def forward(ctx,x,w,bias,labels):
            normalizer = torch.full_like(x[...,0],-torch.inf)
            target = torch.zeros_like(normalizer)
            for j in range(0,len(w),tile):
                z = linear(x,w[j:j+tile])
                if launch:
                    launch('ce_rows',labels.numel(),256,z,bias[j:j+tile],labels,normalizer,target,z.size(-1),j)
                    del z
                    continue
                z.add_(bias[j:j+tile])
                normalizer = torch.logaddexp(normalizer,z.logsumexp(-1))
                y = labels-j
                selected = z.gather(-1,y.clamp(0,z.size(-1)-1).unsqueeze(-1)).squeeze(-1)
                target += selected*((y>=0)&(y<z.size(-1)))
            ctx.save_for_backward(x,w,bias,labels,normalizer)
            return (normalizer-target).mean()

        @staticmethod
        def backward(ctx,grad):
            x,w,bias,labels,lse = ctx.saved_tensors
            dx,dw,db = torch.zeros_like(x),torch.empty_like(w),torch.empty_like(bias)
            for j in range(0,len(w),tile):
                p,b = w[j:j+tile],bias[j:j+tile]
                if tile_vjp:
                    du,dp,dbias = tile_vjp(x,p,b,labels,lse,grad,j)
                else:
                    dz = linear(x,p).add_(b).sub_(lse.unsqueeze(-1)).exp_()
                    y = labels-j
                    idx = y.clamp(0,len(p)-1).unsqueeze(-1)
                    dz.scatter_(-1,idx,dz.gather(-1,idx)-((y>=0)&(y<len(p))).float().unsqueeze(-1))
                    dz.mul_(grad/labels.numel())
                    du = dz@p
                    dp = dz.flatten(0,1).T@x.flatten(0,1)
                    dbias = dz.sum((0,1))
                dx.add_(du)
                dw[j:j+tile] = dp
                db[j:j+tile] = dbias
            return dx,dw,db,None
    return CE.apply
