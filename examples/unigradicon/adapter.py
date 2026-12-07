"""Example adapter for public uniGradICON."""
import torch
from pluguq import RegistrationOutput


class UniGradICONAdapter:
    """Wrap public uniGradICON's feedforward transform predictor.

    Inputs must already be normalized and resized to the model lattice.
    Native maps are full [0,1] pullbacks in tensor-axis channel order,
    matching PlugUQ directly.
    """
    def __init__(self, network):
        self.network = network.eval()

    @torch.no_grad()
    def register(self, source, target, *, return_inverse=False):
        if source.ndim != 5 or source.shape != target.shape or source.shape[1] != 1:
            raise ValueError('Use matching [B,1,D,H,W] source/target tensors')
        if tuple(source.shape[2:]) != tuple(self.network.identity_map.shape[2:]):
            raise ValueError('Resize inputs to the configured model lattice first')
        mapping = self.network.regis_net(source, target)(self.network.identity_map)
        inverse = (self.network.regis_net(target, source)(self.network.identity_map)
                   if return_inverse else None)
        return RegistrationOutput(mapping=mapping, inverse_mapping=inverse)
