"""EOT-PGD with BPDA gradients through SABRE's transform and, optionally, its context."""

import torchattacks

from adversarial_models import context_bpda_enabled, set_context_bpda


class BPDAEOT:
    """Shared EOT-PGD schedule; identity gradient through the transform only."""

    use_context = False

    def __init__(self, model, **settings):
        self.model = model
        self.attack = torchattacks.EOTPGD(model, **settings)

    def __call__(self, images, labels):
        previous = (self.model.use_bpda, context_bpda_enabled(self.model))
        self.model.use_bpda = True
        set_context_bpda(self.model, self.use_context)
        try:
            return self.attack(images, labels)
        finally:
            self.model.use_bpda = previous[0]
            set_context_bpda(self.model, previous[1])


class BPDAEOTCTX(BPDAEOT):
    """Same schedule; identity gradient through the transform and the reconstruction context."""

    use_context = True
