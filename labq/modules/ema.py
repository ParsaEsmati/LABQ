"""Exponential moving average of a module's trainable parameters."""
import torch
import torch.nn as nn


class LitEma(nn.Module):
    """Keeps a shadow copy of every trainable parameter of `model`, updated with a warmed-up decay."""

    def __init__(self, model, decay=0.9999):
        super().__init__()
        if decay < 0.0 or decay > 1.0:
            raise ValueError('Decay must be between 0 and 1')

        self.m_name2s_name = {}
        self.register_buffer('decay', torch.tensor(decay, dtype=torch.float32))
        self.register_buffer('num_updates', torch.tensor(0, dtype=torch.int))

        for name, p in model.named_parameters():
            if p.requires_grad:
                s_name = name.replace('.', '')    # buffer names cannot contain '.'
                self.m_name2s_name.update({name: s_name})
                self.register_buffer(s_name, p.clone().detach().data)

        self.collected_params = []

    def forward(self, model):
        """One EMA update towards the current parameters of `model`."""
        self.num_updates += 1
        decay = min(self.decay, (1 + self.num_updates) / (10 + self.num_updates))
        one_minus_decay = 1.0 - decay

        with torch.no_grad():
            m_param = dict(model.named_parameters())
            shadow_params = dict(self.named_buffers())

            for key in m_param:
                if m_param[key].requires_grad:
                    sname = self.m_name2s_name[key]
                    shadow_params[sname] = shadow_params[sname].type_as(m_param[key])
                    shadow_params[sname].sub_(one_minus_decay * (shadow_params[sname] - m_param[key]))
                else:
                    assert key not in self.m_name2s_name

    def reset(self, model):
        """Restart the average from the current parameters of `model`."""
        self.num_updates.zero_()
        params = dict(model.named_parameters())
        buffers = dict(self.named_buffers())
        with torch.no_grad():
            for name, s_name in self.m_name2s_name.items():
                buffers[s_name].copy_(params[name])

    def copy_to(self, model):
        """Write the averaged parameters into `model`."""
        m_param = dict(model.named_parameters())
        shadow_params = dict(self.named_buffers())
        for key in m_param:
            if m_param[key].requires_grad:
                m_param[key].data.copy_(shadow_params[self.m_name2s_name[key]].data)
            else:
                assert key not in self.m_name2s_name

    def store(self, parameters):
        """Remember the current parameters, to put them back with `restore` after using the averaged ones."""
        self.collected_params = [param.clone() for param in parameters]

    def restore(self, parameters):
        for c_param, param in zip(self.collected_params, parameters):
            param.data.copy_(c_param.data)
