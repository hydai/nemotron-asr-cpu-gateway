import sys
import types

import torch
from nemo.collections.asr.models.hybrid_rnnt_ctc_bpe_models_prompt import (
    EncDecHybridRNNTCTCBPEModelWithPrompt,
)


def patched_transcribe_forward(self, batch, trcfg):
    audio, audio_lens = batch[0], batch[1]
    prompt = batch[4] if len(batch) >= 5 else None

    if prompt is None:
        processed_signal, processed_signal_length = self.preprocessor(input_signal=audio, length=audio_lens)
        encoded, encoded_len = self.encoder(audio_signal=processed_signal, length=processed_signal_length)
        encoded = torch.transpose(encoded, 1, 2)

        prompt_dict = self.cfg.model_defaults.get("prompt_dictionary")
        num_prompts = self.cfg.model_defaults.get("num_prompts", 128)
        prompt_id = prompt_dict[trcfg.target_lang]
        prompt = torch.zeros(
            encoded.shape[0],
            encoded.shape[1],
            num_prompts,
            dtype=torch.float32,
            device=encoded.device,
        )
        prompt[:, :, prompt_id] = 1.0

        out_dtype = encoded.dtype
        encoded = self.prompt_kernel(torch.cat([encoded, prompt], dim=-1)).to(out_dtype)
        encoded = torch.transpose(encoded, 1, 2)
    else:
        encoded, encoded_len = self.forward(input_signal=audio, input_signal_length=audio_lens, prompt=prompt)

    if self.cur_decoder == "rnnt":
        return {"encoded": encoded, "encoded_len": encoded_len}

    logits = self.ctc_decoder(encoder_output=encoded)
    return {"logits": logits, "encoded_len": encoded_len}


def install_nemotron_compat_alias() -> None:
    module_name = "nemo.collections.asr.models.rnnt_bpe_models_prompt"
    module = types.ModuleType(module_name)
    module.EncDecRNNTBPEModelWithPrompt = EncDecHybridRNNTCTCBPEModelWithPrompt
    sys.modules[module_name] = module
    EncDecHybridRNNTCTCBPEModelWithPrompt._transcribe_forward = patched_transcribe_forward


class PromptedEncoder(torch.nn.Module):
    def __init__(self, nemo_model):
        super().__init__()
        self.preprocessor = nemo_model.preprocessor
        self.encoder = nemo_model.encoder
        self.prompt_kernel = nemo_model.prompt_kernel

    def preprocess(self, input_signal, input_signal_length):
        return self.preprocessor(input_signal=input_signal, length=input_signal_length)

    def forward(self, processed_signal, processed_signal_length, prompt_vector):
        encoded, encoded_len = self.encoder(audio_signal=processed_signal, length=processed_signal_length)
        encoded = torch.transpose(encoded, 1, 2)
        prompt = prompt_vector.unsqueeze(1).expand(-1, encoded.shape[1], -1)
        out_dtype = encoded.dtype
        encoded = self.prompt_kernel(torch.cat([encoded, prompt], dim=-1)).to(out_dtype)
        encoded = torch.transpose(encoded, 1, 2)
        return encoded, encoded_len


def prompt_vector_for(model, target_lang: str, batch_size: int = 1):
    prompt_dict = model.cfg.model_defaults.get("prompt_dictionary")
    num_prompts = model.cfg.model_defaults.get("num_prompts", 128)
    if target_lang not in prompt_dict:
        raise ValueError(f"Unknown target language: {target_lang}")
    prompt = torch.zeros(batch_size, num_prompts, dtype=torch.float32)
    prompt[:, prompt_dict[target_lang]] = 1.0
    return prompt
