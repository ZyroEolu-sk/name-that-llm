"""Clasificador Qwen3 con el último token de cada octava capa y de la final."""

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


def concatenate_last_token(hidden_states, attention_mask):
    """Concatena el último token válido de las capas 8, 16, … y la final.

    Sigue la convención de Transformers: el último estado ya incluye la
    normalización final del decoder. No promedia capas ni posiciones.
    """
    if hidden_states is None:
        raise ValueError("Se necesitan los estados ocultos del decoder")
    indices = selected_layer_indices(len(hidden_states) - 1)
    if attention_mask.ndim != 2 or attention_mask.shape != hidden_states[-1].shape[:2]:
        raise ValueError("attention_mask debe tener la forma [batch, tokens] de los estados")
    valid = attention_mask.to(device=hidden_states[-1].device, dtype=torch.bool)
    positions = torch.arange(valid.shape[1], device=valid.device).expand_as(valid)
    last_positions = positions.masked_fill(~valid, -1).amax(dim=1)
    if (last_positions < 0).any():
        raise ValueError("Cada texto debe tener al menos un token válido; máscara vacía")
    batch_indices = torch.arange(valid.shape[0], device=valid.device)
    return torch.cat([hidden_states[i][batch_indices, last_positions] for i in indices], dim=-1)


class Qwen3EveryEighthForSequenceClassification(Qwen3ForSequenceClassification):
    """Cabeza lineal sobre los vectores seleccionados, compatible con PEFT y Trainer."""

    def __init__(self, config):
        if config.model_type != "qwen3":
            raise ValueError("remoto5_2 requiere un modelo de la arquitectura Qwen3")
        indices = selected_layer_indices(config.num_hidden_layers)
        super().__init__(config)
        self.score = nn.Linear(config.hidden_size * len(indices), config.num_labels, bias=False)
        self.config.use_cache = False
        self.post_init()

    def forward(
        self, input_ids=None, attention_mask=None, position_ids=None,
        past_key_values=None, inputs_embeds=None, labels=None, use_cache=None,
        output_attentions=None, output_hidden_states=None, return_dict=None,
        cache_position=None, **kwargs,
    ):
        return_dict = self.config.use_return_dict if return_dict is None else return_dict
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
        features = concatenate_last_token(outputs.hidden_states, attention_mask)
        logits = self.score(features)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits.float(), labels.to(logits.device))
        result = SequenceClassifierOutputWithPast(
            loss=loss, logits=logits, past_key_values=outputs.past_key_values,
            # No entregar estados al Trainer por defecto: solo necesita los logits.
            hidden_states=outputs.hidden_states if output_hidden_states else None,
            attentions=outputs.attentions,
        )
        return result if return_dict else result.to_tuple()
