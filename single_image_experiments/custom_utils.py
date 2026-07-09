# Shared building blocks used across the benchmark:
#   - CauchyNoise / CauchyFidelity: Cauchy noise model and its data-fidelity term.
#   - HuraultProxDenoiser: proximal DRUNet denoiser (Hurault et al.) used by Prox-PnP / PnP-IPA.
#   - RelaxedHuraultProxDenoiser: relaxed variant used by alpha-PnP / Prox-PnP-Relaxed.
import torch
import torch.nn as nn
import deepinv as dinv
from deepinv.optim.data_fidelity import DataFidelity
from deepinv.models.utils import get_weights_url

class CauchyNoise(torch.nn.Module):
    def __init__(self, gamma=0.1):
        super().__init__()
        self.gamma = gamma

    def forward(self, x):
        cauchy_dist = torch.distributions.Cauchy(loc=0.0, scale=self.gamma)
        noise = cauchy_dist.rsample(x.shape).to(x.device)
        y = torch.clamp(x + noise, 0.0, 1.0)
        return y

class CauchyFidelity(DataFidelity):
    def __init__(self, gamma=0.01):
        
        super().__init__()
        self.gamma = gamma

    def forward(self, x, y, physics, **kwargs):
        Ax = physics.A(x)
        residual = (Ax - y) / self.gamma
        return 0.5 * torch.sum(torch.log1p(residual**2))

    def grad(self, x, y, physics, **kwargs):
        Ax = physics.A(x)
        diff = Ax - y
        grad_u = diff / (self.gamma**2 + diff**2)
        return physics.A_adjoint(grad_u)

class HuraultProxDenoiser(nn.Module):
    def __init__(self, device='cuda', act_mode='s', drunet_nb=2):
        super().__init__()
        self.device = device
        self.net = dinv.models.DRUNet(
            in_channels=3, out_channels=3, nb=drunet_nb, act_mode=act_mode, pretrained=None
        )
        url = get_weights_url(model_name="gradientstep", file_name="Prox-DRUNet.ckpt")
        ckpt = torch.hub.load_state_dict_from_url(url, map_location=device, file_name="Prox-DRUNet.ckpt")
        state_dict = ckpt.get('state_dict', ckpt)
        clean_state_dict = {k.replace('student_grad.model.', ''): v for k, v in state_dict.items() if k.startswith('student_grad.model.')}
        self.net.load_state_dict(clean_state_dict, strict=False)
        self.net.to(self.device)
        self.net.eval()

    def calculate_grad(self, x, sigma):
        x = x.float().requires_grad_(True)
        N = self.net(x, sigma)
        JN = torch.autograd.grad(
            outputs=N, inputs=x, grad_outputs=x - N, 
            create_graph=True, only_inputs=True
        )[0]
        Dg = x - N - JN
        return Dg, N

    def forward(self, x, sigma, return_net_val=False, **kwargs):
        sigma_val = sigma.item() if isinstance(sigma, torch.Tensor) else float(sigma)
        with torch.enable_grad():
            x_local = x.clone().detach() 
            Dg, N = self.calculate_grad(x_local, sigma_val)
            x_hat = x_local - Dg
        if not torch.is_grad_enabled():
            x_hat = x_hat.detach()
            N = N.detach()
            Dg = Dg.detach()
        if return_net_val:
            return x_hat, N  
        return x_hat
    


# Relaxed proximal denoiser (over-relaxation factor gamma_relax).
class RelaxedHuraultProxDenoiser(nn.Module):
    def __init__(self, gamma_relax=0.6, device='cuda'):
        super().__init__()
        self.device = device
        self.gamma_relax = gamma_relax
        self.net = dinv.models.DRUNet(in_channels=3, out_channels=3, nb=2, act_mode='s', pretrained=None)
        url = get_weights_url(model_name="gradientstep", file_name="Prox-DRUNet.ckpt")
        ckpt = torch.hub.load_state_dict_from_url(url, map_location=device, file_name="Prox-DRUNet.ckpt")
        state_dict = ckpt.get('state_dict', ckpt)
        clean_state_dict = {k.replace('student_grad.model.', ''): v for k, v in state_dict.items() if k.startswith('student_grad.model.')}
        self.net.load_state_dict(clean_state_dict, strict=False)
        self.net.to(self.device)
        self.net.eval()

    def forward(self, x, sigma, **kwargs):
        sigma_val = sigma.item() if isinstance(sigma, torch.Tensor) else float(sigma)
        with torch.enable_grad():
            x_local = x.clone().detach().float().requires_grad_(True)
            N = self.net(x_local, sigma_val)
            JN = torch.autograd.grad(outputs=N, inputs=x_local, grad_outputs=x_local - N, create_graph=True, only_inputs=True)[0]
            Dg = x_local - N - JN
            x_hat = x_local - (self.gamma_relax * Dg)
        return x_hat.detach() if not torch.is_grad_enabled() else x_hat