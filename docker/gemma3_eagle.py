"""vLLM'in Gemma 3 siniflarina EAGLE-3/DFlash arayuzunu ekler (llama.py ile ayni kalip)."""
import pathlib
import vllm

D = pathlib.Path(vllm.__file__).parent / "model_executor/models"


def sub(text, old, new):
    assert text.count(old) == 1, "beklenen parca bulunamadi: " + old
    return text.replace(old, new)


p = D / "gemma3.py"
s = p.read_text()
s = sub(s, "class Gemma3MLP(nn.Module):",
        "from .interfaces import EagleModelMixin, SupportsEagle3\n\n\nclass Gemma3MLP(nn.Module):")
s = sub(s, "class Gemma3Model(nn.Module):",
        "class Gemma3Model(nn.Module, EagleModelMixin):\n    supports_aux_hidden_states_over_pp = True\n")
s = sub(s, """        for layer in islice(self.layers, self.start_layer, self.end_layer):
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                **kwargs,
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {"hidden_states": hidden_states, "residual": residual}
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states
""", """        aux_hidden_states: list[torch.Tensor] = []
        if get_pp_group().is_first_rank:
            self._maybe_add_hidden_state(
                aux_hidden_states, self.start_layer, hidden_states, residual
            )
        for idx, layer in enumerate(
            islice(self.layers, self.start_layer, self.end_layer),
            start=self.start_layer,
        ):
            hidden_states, residual = layer(
                positions,
                hidden_states,
                residual,
                **kwargs,
            )
            self._maybe_add_hidden_state(
                aux_hidden_states, idx + 1, hidden_states, residual
            )
        if not get_pp_group().is_last_rank:
            return IntermediateTensors(
                {
                    "hidden_states": hidden_states,
                    "residual": residual,
                    **self.pack_local_aux_hidden_states(aux_hidden_states),
                }
            )
        hidden_states, _ = self.norm(hidden_states, residual)
        if len(aux_hidden_states) > 0:
            return hidden_states, aux_hidden_states
        return hidden_states
""")
s = sub(s, "class Gemma3ForCausalLM(nn.Module, SupportsLoRA, SupportsPP):",
        "class Gemma3ForCausalLM(nn.Module, SupportsLoRA, SupportsPP, SupportsEagle3):")
p.write_text(s)

p = D / "gemma3_mm.py"
s = p.read_text()
s = sub(s, "from .interfaces import", "from .interfaces import SupportsEagle3\nfrom .interfaces import")
s = sub(s, "SupportsEncoderCudaGraph\n):\n    packed_modules_mapping",
        "SupportsEncoderCudaGraph, SupportsEagle3\n):\n    packed_modules_mapping")
p.write_text(s)
import importlib
importlib.import_module("vllm.model_executor.models.gemma3_mm")
importlib.import_module("vllm.model_executor.models.gemma3")
print("yama uygulandi")
