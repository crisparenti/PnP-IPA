# PnP-IPA restoration engine (Algorithm 1 + inexact prox Algorithm 2).
# Plug-and-Play Inexact Proximal Algorithm with line search, used by the
# PnP-IPA solver. The few hyperparameters that change per experiment config
# are passed in by the solver from the central config table; everything
# else is constant across all experiments.
import torch
import torch.nn as nn
import deepinv as dinv


class PnP_IPA(nn.Module):
    def __init__(self, prior, data_fidelity, lamb, alpha, sigma_denoiser, x_init=None,
                 maxitr=1e6, max_iter_inner=50, max_iter_ls=10,
                 alpha_decrease_every=10, alpha_decrease_factor=3.0,
                 alpha_min=1e2, alpha_max=1e6, print_each_step=True, tol=1e-4,
                 tau_stat=1e-6, box=(-1.0, 2.0)):

        super().__init__()

        self.prior = prior
        self.data_fidelity = data_fidelity
        self.lamb = lamb
        self.alpha = alpha
        self.sigma_denoiser = sigma_denoiser
        self.maxitr = maxitr
        self.max_iter_inner = max_iter_inner
        self.max_iter_ls = max_iter_ls
        self.alpha_decrease_every = alpha_decrease_every
        self.alpha_decrease_factor = alpha_decrease_factor
        self.alpha_min = alpha_min
        self.alpha_max = alpha_max
        self.print_each_step = print_each_step
        self.tol = tol
        self.x_init = x_init
        self.tau_stat = tau_stat
        self.box = box

    def proj_C(self, x):
        """Projection onto the box C"""
        return torch.clamp(x, self.box[0], self.box[1])

    def calc_f0(self, x, y_obs, physics):
        """f0(x) = f_data(x) + (1/2) d_C^2(x) - (lambda/2)||x||^2"""
        f_data = self.data_fidelity(x, y_obs, physics).sum()
        dist_C = 0.5 * torch.norm(x - self.proj_C(x))**2
        concave_term = - (self.lamb / 2.0) * torch.norm(x)**2
        return f_data + dist_C + concave_term

    def grad_f0(self, x, y_obs, physics):
        """grad_f0(x) = grad_f_data(x) + (x - P_C(x)) - lambda * x"""
        grad_data = self.data_fidelity.grad(x, y_obs, physics)
        grad_dist_C = x - self.proj_C(x)
        grad_concave = -self.lamb * x
        return grad_data + grad_dist_C + grad_concave

    def hsigma(self, x):
        """h_sigma(x) = 0.5 * ||x||^2 - 0.5 * ||x - D(x)||^2"""
        torch.set_grad_enabled(True)
        x_req = x.clone().requires_grad_(True)
        nabla_g, N_x = self.prior.calculate_grad(x_req, self.sigma_denoiser)
        torch.set_grad_enabled(False)

        g_x = 0.5 * torch.norm(x - N_x.detach())**2
        return 0.5 * torch.norm(x)**2 - g_x

    def prox_inner(self, v, alpha_k, lamb, gradf_0, x_old, U_old):
        """Algorithm 2: inexact denoiser-based proximal step.

        Returns (y_tilde, f1(y_tilde), inner iterations, status), where status is
        "converged" (inner stopping rule met), "stationary" (stationarity test met:
        x_old is returned as an approximate stationary point) or "max_iter" (the
        iteration cap was reached before either test).
        """
        omega = 1.0 / (alpha_k * lamb)
        u = omega * v
        p = u.clone().requires_grad_(False)
        step_size_inner = 1.0 / (1.0 + 2.0 * omega)
        x_old_norm = torch.norm(x_old)
        status = "max_iter"

        for i in range(self.max_iter_inner):
            torch.set_grad_enabled(True)
            p.requires_grad_(True)
            nabla_g, N = self.prior.calculate_grad(p, self.sigma_denoiser)
            torch.set_grad_enabled(False)

            D_p = p - nabla_g.detach()     # denoised p
            grad_G = p - u + omega * D_p   # gradient of G at p
            y_tilde = D_p                  # output of the (inexact) proximal step

            g_p = 0.5 * torch.norm(p - N.detach())**2
            hsigma_p = 0.5 * torch.norm(p)**2 - g_p

            f_1_at_y_tilde = lamb * (torch.sum(p * y_tilde) - hsigma_p)

            d = y_tilde - x_old
            test = torch.sum(gradf_0 * d) + torch.norm(d)**2 / (2 * alpha_k) + f_1_at_y_tilde - U_old
            gradG_norm = torch.norm(grad_G)

            if test < 0 and gradG_norm <= torch.sqrt(-test) / 2:  # test<0 avoids sqrt of a negative
                status = "converged"
                break

            p = p - step_size_inner * grad_G

            r = torch.norm(d) + 2.0 * gradG_norm
            r_rel = (r / x_old_norm).item()
            self.min_r_rel = min(self.min_r_rel, r_rel)
            if r_rel <= self.tau_stat:
                status = "stationary"
                break

        return y_tilde, f_1_at_y_tilde, i + 1, status

    @torch.no_grad()
    def forward(self, y, physics, x_init=None, clean_img=None, callback=None):
        """Algorithm 1 (outer loop)."""

        device = y.device

        if x_init is None:
            x = physics.A_adjoint(y)
        else:
            x = x_init

        alpha_k = torch.tensor(self.alpha, device=device)
        alpha_min = torch.tensor(self.alpha_min, device=device)
        alpha_max = torch.tensor(self.alpha_max, device=device)

        delta, Omega = 0.5, 1e-4

        torch.set_grad_enabled(True)
        x_req = x.clone().requires_grad_(True)
        nabla_g, N = self.prior.calculate_grad(x_req, self.sigma_denoiser)
        torch.set_grad_enabled(False)

        p_start = x                      # first p must be the initialization of x to get the correct U
        x = p_start - nabla_g.detach()   # denoised p_start
        U = self.lamb * (torch.sum(p_start * x) - self.hsigma(p_start))

        # Per-iteration histories for convergence diagnostics
        self.merit_history = []         # accepted merit value Phi
        self.ls_history = []            # backtracks performed by the line search
        self.alpha_history = []         # value of alpha_k used at the iteration
        self.inner_iters_history = []   # inner iterations done by prox_inner

        # "Last" snapshots read by the Benchopt solver bridge after each callback
        self.last_alpha = float(self.alpha)
        self.last_ls_iters = 0
        self.last_inner_iters = 0

        # Safeguard diagnostics (not used by the algorithm itself)
        self.min_r_rel = float("inf")   # smallest r_{k,j} / ||x^k|| seen
        self.stationary = False         # stationarity test triggered
        self.converged = False          # stopping tolerance reached
        self.inner_cap_hits = 0         # Algorithm 2 stopped by max_iter_inner
        self.ls_cap_hits = 0            # line search stopped by max_iter_ls
        self.max_dist_C = torch.norm(x - self.proj_C(x)).item()  # max d_C(x^k)

        for i in range(self.maxitr):

            eta = 1.0
            x_old = x.clone()
            U_old = U.clone()

            # Forward step
            grad_at_x_old = self.grad_f0(x_old, y, physics)
            z = x_old - alpha_k * grad_at_x_old
            f0_at_x_old = self.calc_f0(x_old, y, physics)  # needed for the line search condition

            # Prox step
            y_tilde, f_1_at_y_tilde, inner_iters, status = self.prox_inner(z, alpha_k, self.lamb, grad_at_x_old, x_old, U_old)

            if status == "stationary":
                self.stationary = True
                if self.print_each_step:
                    print(f'-> Stationarity test triggered at iteration {i + 1}')
                return x_old
            if status == "max_iter":
                self.inner_cap_hits += 1

            # Line search
            d = y_tilde - x_old
            Delta = torch.sum(grad_at_x_old * d) + torch.norm(d)**2 / (2 * alpha_k) + f_1_at_y_tilde - U_old
            Phi_old = f0_at_x_old + U_old
            F_y_tilde = self.calc_f0(y_tilde, y, physics) + f_1_at_y_tilde

            x_new = x_old + eta * d
            U_new = eta * f_1_at_y_tilde + (1 - eta) * U_old
            Phi_new = self.calc_f0(x_new, y, physics) + U_new

            ls_iters = 0
            while torch.minimum(Phi_new, F_y_tilde) > Phi_old + Omega * eta * Delta and ls_iters < self.max_iter_ls:
                eta = delta * eta
                x_new = x_old + eta * d
                U_new = eta * f_1_at_y_tilde + (1 - eta) * U_old
                Phi_new = self.calc_f0(x_new, y, physics) + U_new
                ls_iters += 1
            if torch.minimum(Phi_new, F_y_tilde) > Phi_old + Omega * eta * Delta:
                self.ls_cap_hits += 1

            # Updating rule
            if F_y_tilde <= Phi_new:
                x = y_tilde
                U = f_1_at_y_tilde
                Phi_new = F_y_tilde
            else:
                x = x_new
                U = U_new
            self.max_dist_C = max(self.max_dist_C, torch.norm(x - self.proj_C(x)).item())

            # Record per-iteration diagnostics.
            self.merit_history.append(Phi_new.item())
            self.ls_history.append(int(ls_iters))
            self.alpha_history.append(float(alpha_k))
            self.inner_iters_history.append(int(inner_iters))
            self.last_alpha = float(alpha_k)
            self.last_ls_iters = int(ls_iters)
            self.last_inner_iters = int(inner_iters)

            if callback is not None:
                callback(x, x_old)

            # Convergence check
            diff_norm = torch.norm(x - x_old)
            x_old_norm = torch.norm(x_old)
            rel_diff = diff_norm / (x_old_norm + 1e-8)

            if rel_diff < self.tol:
                self.converged = True
                if self.print_each_step:
                    print(f'-> Convergence reached at iteration {i + 1} (rel_diff: {rel_diff.item():.2e} < {self.tol})')
                return x

            # Decreasing alpha_k and clamping
            if i % self.alpha_decrease_every == 0 and i > 0:
                alpha_k = alpha_k / self.alpha_decrease_factor

            alpha_k = torch.clamp(alpha_k, min=alpha_min, max=alpha_max)

        return x
