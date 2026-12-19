import torch
@torch.no_grad()
def fit_head(actor, obs, labels, carry, keep):
    """Ridge regression on the actor's final Z logit, keeping the other rows frozen."""
    h = actor.latent_pi(obs)
    features = torch.cat((h, torch.ones(len(h), 1)), dim=1).double()
    prior = torch.cat((actor.mu.weight[2], actor.mu.bias[2:3])).double()
    center = carry[:, None].double()
    target = torch.atanh(labels[:, 2].double().clamp(-.985, .985))
    residual = (target - features @ prior) * center[:, 0]
    scale = (1 - center) * keep + center
    gram = features.T @ (features * scale)
    adjustment = torch.linalg.solve(gram + 2. * torch.eye(len(prior), dtype=gram.dtype),
                                    features.T @ residual)
    return prior.float(), adjustment.float()


@torch.no_grad()
def replace_z(actor, weights):
    actor.mu.weight[2].copy_(weights[:-1])
    actor.mu.bias[2].copy_(weights[-1])


