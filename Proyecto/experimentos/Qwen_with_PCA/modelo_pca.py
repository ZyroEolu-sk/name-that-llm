"""Clasificación con un PCA por cada octava capa de Qwen3 y por la capa final."""

from pathlib import Path

from safetensors.torch import load_file, save_file
from sklearn.decomposition import PCA
import torch
from torch import nn
from transformers import Qwen3ForSequenceClassification
from transformers.modeling_outputs import SequenceClassifierOutputWithPast


LAYER_STRIDE = 8


def selected_layer_indices(num_hidden_layers):
    """Índices en hidden_states, donde 0 corresponde a los embeddings de entrada."""
    if num_hidden_layers < LAYER_STRIDE:
        raise ValueError("El modelo debe tener al menos 8 capas de decoder")
    return (*range(LAYER_STRIDE, num_hidden_layers, LAYER_STRIDE), num_hidden_layers)


def last_token_per_layer(hidden_states, attention_mask):
    """Devuelve [texto, capa, característica] en orden de las capas 8, 16, … y la final."""
    if hidden_states is None:
        raise ValueError("Se necesitan los estados ocultos del decoder")
    indices = selected_layer_indices(len(hidden_states) - 1)
    if attention_mask.ndim != 2 or attention_mask.shape != hidden_states[-1].shape[:2]:
        raise ValueError("attention_mask debe tener la forma [batch, tokens] de los estados")
    valid = attention_mask.to(device=hidden_states[-1].device, dtype=torch.bool)
    positions = torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
    last_positions = positions.masked_fill(~valid, -1).amax(dim=1)
    if (last_positions < 0).any():
        raise ValueError("Cada texto debe tener al menos un token válido")
    batch_indices = torch.arange(valid.shape[0], device=valid.device)
    return torch.stack([hidden_states[i][batch_indices, last_positions] for i in indices], dim=1)


class Qwen3PCAForSequenceClassification(Qwen3ForSequenceClassification):
    def __init__(self, config):
        if config.model_type != "qwen3":
            raise ValueError("Qwen_with_PCA requiere un decoder Qwen3")
        indices = selected_layer_indices(config.num_hidden_layers)
        k = config.pca_components
        if type(k) is not int or not 1 <= k <= config.hidden_size:
            raise ValueError("pca_components debe ser un entero entre 1 y hidden_size")
        super().__init__(config)
        self.layer_indices = indices
        self.score = nn.Linear(len(indices) * k, config.num_labels, bias=False)
        # PEFT guarda score y LoRA en el adaptador. El PCA tiene su propio archivo FP32.
        self.register_buffer("pca_means", None, persistent=False)
        self.register_buffer("pca_bases", None, persistent=False)
        self.config.use_cache = False
        self.post_init()

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        output_attentions=None, output_hidden_states=None, return_dict=None,
        cache_position=None, **kwargs,
    ):
        if self.pca_means is None:
            raise ValueError("Hay que ajustar o cargar el PCA antes de clasificar")
        if attention_mask is None:
            if input_ids is not None:
                attention_mask = (
                    input_ids.ne(self.config.pad_token_id)
                    if self.config.pad_token_id is not None else torch.ones_like(input_ids)
                )
            elif inputs_embeds is not None:
                attention_mask = torch.ones(inputs_embeds.shape[:2], device=inputs_embeds.device)
            else:
                raise ValueError("Se necesitan input_ids o inputs_embeds")
        outputs = self.model(
            input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
            past_key_values=past_key_values, inputs_embeds=inputs_embeds,
            use_cache=False if use_cache is None else use_cache,
            output_attentions=output_attentions, output_hidden_states=True,
            return_dict=True, cache_position=cache_position, **kwargs,
        )
        vectors = last_token_per_layer(outputs.hidden_states, attention_mask)
        with torch.autocast(device_type=vectors.device.type, enabled=False):
            centered = vectors.float() - self.pca_means
            projected = torch.einsum("blh,lkh->blk", centered, self.pca_bases)
        logits = self.score(projected.flatten(1).to(self.score.weight.dtype))
        loss = None if labels is None else nn.functional.cross_entropy(logits.float(), labels.to(logits.device))
        result = SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions,
        )
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
        return result if return_dict else result.to_tuple()


def _install_pca(model, means, bases):
    hidden = model.config.hidden_size
    num_layers = len(model.layer_indices)
    if means.shape != (num_layers, hidden) or bases.shape != (
        num_layers, model.config.pca_components, hidden
    ):
        raise ValueError("Las dimensiones del PCA son incompatibles con el clasificador")
    if any(t.dtype != torch.float32 or not torch.isfinite(t).all() for t in (means, bases)):
        raise ValueError("Las medias y los componentes del PCA deben ser valores FP32 finitos")
    model.pca_means = means.to(model.device)
    model.pca_bases = bases.to(model.device)


@torch.no_grad()
def fit_layer_pca(model, train_loader, seed):
    """Calibra el PCA con el backbone inicial y una pasada por el conjunto de train."""
    n = len(train_loader.dataset)
    hidden, k = model.config.hidden_size, model.config.pca_components
    if k > n - 1:
        raise ValueError(f"Con {n} textos de entrenamiento se admiten como máximo {n - 1} componentes")
    # Una matriz en RAM por capa seleccionada, con un vector por texto.
    samples = torch.empty(len(model.layer_indices), n, hidden, device="cpu", dtype=torch.float32)
    offset = 0
    was_training = model.training
    model.eval()
    try:
        for batch in train_loader:
            inputs = {key: value.to(model.device) for key, value in batch.items() if key != "labels"}
            states = model.model(**inputs, output_hidden_states=True, use_cache=False, return_dict=True).hidden_states
            vectors = last_token_per_layer(states, inputs["attention_mask"])
            del states
            end = offset + vectors.shape[0]
            samples[:, offset:end].copy_(vectors.transpose(0, 1))
            offset = end
    finally:
        model.train(was_training)
    if offset != n:
        raise ValueError("El muestreo de calibración debe recorrer todo el conjunto de train una vez")

    means, bases = [], []
    for layer in samples:
        pca = PCA(n_components=k, svd_solver="randomized", random_state=seed, copy=False)
        pca.fit(layer.numpy())
        means.append(torch.from_numpy(pca.mean_))
        bases.append(torch.from_numpy(pca.components_))
    _install_pca(model, torch.stack(means), torch.stack(bases))


def save_layer_pca(model, path):
    if model.pca_means is None:
        raise ValueError("Hay que ajustar o cargar el PCA antes de guardarlo")
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    save_file({
        "hidden_states_indices": torch.tensor(model.layer_indices, dtype=torch.int64),
        "pca_means": model.pca_means.cpu().contiguous(),
        "pca_bases": model.pca_bases.cpu().contiguous(),
    }, str(temporary))
    temporary.replace(path)


def load_layer_pca(model, path):
    tensors = load_file(str(path), device="cpu")
    if tensors.keys() != {"hidden_states_indices", "pca_means", "pca_bases"}:
        raise ValueError("El archivo PCA debe contener los índices de las capas, sus medias y sus bases")
    indices = tensors["hidden_states_indices"]
    if indices.dtype != torch.int64 or indices.tolist() != list(model.layer_indices):
        raise ValueError(f"Los índices de las capas del PCA no coinciden con {model.layer_indices}")
    _install_pca(model, tensors["pca_means"], tensors["pca_bases"])
