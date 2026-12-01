"""Generation-only controls. Latent draws and all fitted parameters are retained."""
from contextlib import contextmanager
from types import MethodType
import torch
from treevae.model import tree_ratio_to_proportions

@contextmanager
def sampling_control(model,family,mode):
    if mode=='stochastic':yield;return
    assert mode in ['output_mean_counts','direct']
    assert not getattr(model,'zero_inflated',False),'Gating is outside this comparison'
    saved={}
    def set_attr(name,value):
        saved[name]=(name in model.__dict__,getattr(model,name,None));setattr(model,name,value)
    original_props=model._gated_props
    if family=='dm':
        def props(self,z,s,apply_gate,**kw):
            alpha,_=self.decode(z,s);return alpha/alpha.sum(-1,keepdim=True)
        set_attr('_gated_props',MethodType(props,model))
    elif family=='dtm':
        def props(self,z,s,apply_gate,**kw):
            a,b,_=self.decode(z,s);psi=torch.logit((a/(a+b)).clamp(1e-6,1-1e-6))
            return tree_ratio_to_proportions(psi,self.left_mask,self.parent_mask)
        set_attr('_gated_props',MethodType(props,model))
    elif family in ['ln','ltn','pln']:
        if family=='ln':assert model.logit_dist=='legacy'
        if family=='ltn':assert model.psi_dist=='legacy'
        dim=model.n_nodes if family=='ltn' else model.K
        def props(self,z,s,apply_gate,**kw):
            kw['eps']=z.new_zeros(z.shape[0],dim)
            return original_props(z,s,apply_gate,**kw)
        set_attr('_gated_props',MethodType(props,model))
    elif family=='plntree':
        chain=model._prior_chain
        def prior_chain(self,h_dec,sample=True):return chain(h_dec,sample=False)
        set_attr('_prior_chain',MethodType(prior_chain,model))
    else:raise ValueError(family)
    if mode=='direct':
        set_attr('direct_compositions',True)
        if family in ['pln','plntree']:
            def total(self,log_rate):return log_rate.clamp(max=20.).exp().clamp(1.,1e12).reshape(-1,1)
            set_attr('_draw_total',MethodType(total,model))
    try:yield
    finally:
        for name,(was_local,value) in reversed(list(saved.items())):
            if was_local:setattr(model,name,value)
            else:delattr(model,name)
