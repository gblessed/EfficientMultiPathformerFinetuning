from __future__ import annotations

import torch
from sklearn.metrics import mean_squared_error
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import numpy as np
from typing import Dict
try:
    from generator_things.geometry import *
    from generator_things import consts as c
    from generator_things.channel import _generate_MIMO_channel, ChannelParameters, generate_MIMO_channel_torch
except ImportError:
    # The corridor fine-tuner does not use the optional channel-estimation helpers.
    c = None
    ChannelParameters = None

from typing import Tuple, Optional
from numpy.typing import NDArray

criterion =  torch.nn.MSELoss()
def generate_paths(model, prompt, env, env_prop, max_steps=25, stop_threshold=0.5):
    """
    Generate paths autoregressively.
    """
    model.eval()
    prompt = prompt.unsqueeze(0).cuda()  # (1, prompt_dim)
    env = env.unsqueeze(0).cuda()  # (1, prompt_dim)
    env_prop = env_prop.unsqueeze(0).cuda()  # (1, prompt_dim)
    # Start with SOS tokens (delay, power, phase, aoa_az, aoa_el, aod_az, aod_el)
    cur = torch.zeros(1, 1, 7).cuda()  # (1, 1, 7)
    inter_str = -1 * torch.ones(1, 1, 4).cuda()  # (1, 1, 4) - interaction labels

    outputs = []
    outputs_inter_str = []

    for t in range(max_steps):
        # Forward pass - unpack expanded outputs (including aoa/aod preds)
        model_outputs = model(prompt, cur, inter_str, env, env_prop, pre_train = False)
        if len(model_outputs) == 13:
            d, p, s, c, ph, az_s, az_c, az, el_s, el_c, el, pathcounts, inter_str_logits = model_outputs
            aod_az = None
            aod_el = None
        else:
            (
                d,
                p,
                s,
                c,
                ph,
                az_s,
                az_c,
                az,
                el_s,
                el_c,
                el,
                aod_az_s,
                aod_az_c,
                aod_az,
                aod_el_s,
                aod_el_c,
                aod_el,
                pathcounts,
                inter_str_logits,
            ) = model_outputs

        # Get last timestep predictions
        d_t = d[:, -1]           # (1,)
        p_t = p[:, -1]           # (1,)
        ph_t = ph[:, -1]         # (1,)
        az_t = az[:, -1]
        el_t = el[:, -1]
        if aod_az is not None:
            aod_az_t = aod_az[:, -1]
            aod_el_t = aod_el[:, -1]
        inter_logits_t = inter_str_logits[:, -1]  # (1, 4)

        # Convert logits to binary predictions
        inter_pred_t = (torch.sigmoid(inter_logits_t) > 0.5).float()  # (1, 4) - binary [0, 1]

        # Store outputs (delay, power, phase, aoa_az, aoa_el, aod_az, aod_el)
        if aod_az is None:
            outputs.append(torch.stack([d_t, p_t, ph_t, az_t, el_t], dim=-1))
        else:
            outputs.append(torch.stack([d_t, p_t, ph_t, az_t, el_t, aod_az_t, aod_el_t], dim=-1))
        outputs_inter_str.append(inter_pred_t)

        # Append predictions for next iteration
        if aod_az is None:
            next_path = torch.stack([d_t, p_t, ph_t, az_t, el_t], dim=-1).unsqueeze(1)
        else:
            next_path = torch.stack([d_t, p_t, ph_t, az_t, el_t, aod_az_t, aod_el_t], dim=-1).unsqueeze(1)
        cur = torch.cat([cur, next_path], dim=1)

        # Use binary predictions for interactions
        inter_str = torch.cat([inter_str, inter_pred_t.unsqueeze(1)], dim=1)  # (1, t+2, 4)

    return (torch.stack(outputs, dim=1).squeeze(0).detach().cpu(),  # (T, 7)
            pathcounts, 
            torch.stack(outputs_inter_str, dim=1).squeeze(0).detach().cpu())  # (T, 4)



def generate_paths_no_env(model, prompt, max_steps=25, stop_threshold=0.5):
    """
    Generate paths autoregressively.
    """
    model.eval()
    prompt = prompt.unsqueeze(0).cuda()  # (1, prompt_dim)

    # Start with SOS tokens (delay, power, phase, aoa_az, aoa_el, aod_az, aod_el)
    cur = torch.zeros(1, 1, 7).cuda()  # (1, 1, 7)
    inter_str = -1 * torch.ones(1, 1, 4).cuda()  # (1, 1, 4) - interaction labels

    outputs = []
    outputs_inter_str = []

    for t in range(max_steps):
        # Forward pass - unpack expanded outputs (including aoa/aod preds)
        model_outputs = model(prompt, cur, inter_str)
        if len(model_outputs) == 13:
            d, p, s, c, ph, az_s, az_c, az, el_s, el_c, el, pathcounts, inter_str_logits = model_outputs
            aod_az = None
            aod_el = None
        else:
            (
                d,
                p,
                s,
                c,
                ph,
                az_s,
                az_c,
                az,
                el_s,
                el_c,
                el,
                aod_az_s,
                aod_az_c,
                aod_az,
                aod_el_s,
                aod_el_c,
                aod_el,
                pathcounts,
                inter_str_logits,
            ) = model_outputs

        # Get last timestep predictions
        d_t = d[:, -1]           # (1,)
        p_t = p[:, -1]           # (1,)
        ph_t = ph[:, -1]         # (1,)
        az_t = az[:, -1]
        el_t = el[:, -1]
        if aod_az is not None:
            aod_az_t = aod_az[:, -1]
            aod_el_t = aod_el[:, -1]
        inter_logits_t = inter_str_logits[:, -1]  # (1, 4)

        # Convert logits to binary predictions
        inter_pred_t = (torch.sigmoid(inter_logits_t) > 0.5).float()  # (1, 4) - binary [0, 1]

        # Store outputs (delay, power, phase, aoa_az, aoa_el, aod_az, aod_el)
        if aod_az is None:
            outputs.append(torch.stack([d_t, p_t, ph_t, az_t, el_t], dim=-1))
        else:
            outputs.append(torch.stack([d_t, p_t, ph_t, az_t, el_t, aod_az_t, aod_el_t], dim=-1))
        outputs_inter_str.append(inter_pred_t)

        # Append predictions for next iteration
        if aod_az is None:
            next_path = torch.stack([d_t, p_t, ph_t, az_t, el_t], dim=-1).unsqueeze(1)
        else:
            next_path = torch.stack([d_t, p_t, ph_t, az_t, el_t, aod_az_t, aod_el_t], dim=-1).unsqueeze(1)
        cur = torch.cat([cur, next_path], dim=1)

        # Use binary predictions for interactions
        inter_str = torch.cat([inter_str, inter_pred_t.unsqueeze(1)], dim=1)  # (1, t+2, 4)

    return (torch.stack(outputs, dim=1).squeeze(0).detach().cpu(),  # (T, 7)
            pathcounts, 
            torch.stack(outputs_inter_str, dim=1).squeeze(0).detach().cpu())  # (T, 4)


def generate_paths_no_env_batch(model, prompts, max_steps=25, stop_threshold=0.5):
    """
    Generate paths autoregressively for a batch of prompts.
    prompts: (B, prompt_dim)
    Returns:
        generated: (B, T, 7) on CPU
        pathcounts: from model (last step)
        inter_str_pred: (B, T, 4) on CPU
    """
    model.eval()
    device = next(model.parameters()).device
    B = prompts.size(0)
    prompts = prompts.to(device)
    cur = torch.zeros(B, 1, 7, device=device)
    inter_str = -1 * torch.ones(B, 1, 4, device=device)
    outputs = []
    outputs_inter_str = []
    for t in range(max_steps):
        model_outputs = model(prompts, cur, inter_str)
        if len(model_outputs) == 13:
            d, p, s, c, ph, az_s, az_c, az, el_s, el_c, el, pathcounts, inter_str_logits = model_outputs
            aod_az = None
            aod_el = None
        else:
            (
                d,
                p,
                s,
                c,
                ph,
                az_s,
                az_c,
                az,
                el_s,
                el_c,
                el,
                aod_az_s,
                aod_az_c,
                aod_az,
                aod_el_s,
                aod_el_c,
                aod_el,
                pathcounts,
                inter_str_logits,
            ) = model_outputs
        d_t = d[:, -1]
        p_t = p[:, -1]
        ph_t = ph[:, -1]
        az_t = az[:, -1]
        el_t = el[:, -1]
        if aod_az is not None:
            aod_az_t = aod_az[:, -1]
            aod_el_t = aod_el[:, -1]
        inter_logits_t = inter_str_logits[:, -1]
        inter_pred_t = (torch.sigmoid(inter_logits_t) > 0.5).float()
        if aod_az is None:
            outputs.append(torch.stack([d_t, p_t, ph_t, az_t, el_t], dim=-1))
        else:
            outputs.append(torch.stack([d_t, p_t, ph_t, az_t, el_t, aod_az_t, aod_el_t], dim=-1))
        outputs_inter_str.append(inter_pred_t)
        if aod_az is None:
            next_path = torch.stack([d_t, p_t, ph_t, az_t, el_t], dim=-1).unsqueeze(1)
        else:
            next_path = torch.stack([d_t, p_t, ph_t, az_t, el_t, aod_az_t, aod_el_t], dim=-1).unsqueeze(1)
        cur = torch.cat([cur, next_path], dim=1)
        inter_str = torch.cat([inter_str, inter_pred_t.unsqueeze(1)], dim=1)
    return (
        torch.stack(outputs, dim=1).detach().cpu(),
        pathcounts,
        torch.stack(outputs_inter_str, dim=1).detach().cpu(),
    )


def masked_loss_pre_train(delay_pred, power_pred, sin_pred, cos_pred, phase_pred,
                path_length_predict, interaction_logits, targets, path_length_targets,
                interaction_targets, pad_value=500, interaction_weight=0.1):
    """
    Added interaction prediction loss as auxiliary task.

    Args:
        interaction_logits: (B, T, 4) - logits for [R, D, S, T]
        interaction_targets: (B, T, 4) - binary labels, -1 for invalid
        interaction_weight: weight for interaction loss
    """
    delay_t, power_t, phase_t = targets[:, :, 0], targets[:, :, 1], targets[:, :, 2]
    sinp = torch.sin(phase_t)
    cosp = torch.cos(phase_t)

    # Mask for valid paths

    mask = (delay_t != pad_value)


    # Existing losses
    loss_delay = ((delay_pred - delay_t)**2)[mask].mean()
    loss_power = ((power_pred - power_t)**2)[mask].mean()
    loss_sin = ((sin_pred - sinp)**2)[mask].mean()
    loss_cos = ((cos_pred - cosp)**2)[mask].mean()
    loss_phase = (loss_sin + loss_cos) / 2

    loss_path_length = ((path_length_targets - path_length_predict)**2).mean() * 0.0

    # NEW: Multi-label interaction loss
    # Mask: valid interactions (not -1)
    interaction_mask = (interaction_targets[:, :, 0] != -1)  # (B, T)

    if interaction_mask.any():
        # Binary cross-entropy for multi-label classification
        valid_logits = interaction_logits[interaction_mask]  # (N, 4)
        valid_targets = interaction_targets[interaction_mask]  # (N, 4)

        loss_interaction = F.binary_cross_entropy_with_logits(
            valid_logits,
            valid_targets,
            reduction='mean'
        )
    else:
        loss_interaction = torch.tensor(0.0, device=delay_pred.device)

    total_loss = (loss_delay + loss_power + loss_phase +
                  loss_path_length + interaction_weight * loss_interaction)

    # total_loss = (loss_delay +
    #              + interaction_weight * loss_interaction)

    return (total_loss, loss_delay, loss_power, loss_phase,
            loss_path_length, loss_interaction)

def masked_loss(delay_pred, power_pred, phase_sin_pred, phase_cos_pred, phase_pred,
                az_sin_pred, az_cos_pred, az_pred, el_sin_pred, el_cos_pred, el_pred,
                *rest, finetune=None, pad_value=500, interaction_weight=0.1, path_padding_mask=None,
                time_step_weighted=False):
    """
    Added interaction prediction loss as auxiliary task.
    
    Args:
        interaction_logits: (B, T, 4) - logits for [R, D, S, T]
        interaction_targets: (B, T, 4) - binary labels, -1 for invalid
        interaction_weight: weight for interaction loss
        time_step_weighted: if True, weight per-step losses by (1/2)**n for time index n (earlier steps weighted more)
    """
    if len(rest) == 5:
        aod_az_sin_pred = aod_az_cos_pred = aod_az_pred = None
        aod_el_sin_pred = aod_el_cos_pred = aod_el_pred = None
        path_length_predict, interaction_logits, targets, path_length_targets, interaction_targets = rest
    elif len(rest) == 11:
        (
            aod_az_sin_pred,
            aod_az_cos_pred,
            aod_az_pred,
            aod_el_sin_pred,
            aod_el_cos_pred,
            aod_el_pred,
            path_length_predict,
            interaction_logits,
            targets,
            path_length_targets,
            interaction_targets,
        ) = rest
    else:
        raise ValueError(f"Unexpected masked_loss argument count: {len(rest)} trailing arguments")

    has_aod_targets = targets.size(-1) >= 7 and aod_az_sin_pred is not None

    delay_t = targets[:, :, 0]
    power_t = targets[:, :, 1]
    phase_t = targets[:, :, 2]
    az_t = targets[:, :, 3]
    el_t = targets[:, :, 4]
    if has_aod_targets:
        aod_az_t = targets[:, :, 5]
        aod_el_t = targets[:, :, 6]

    sinp = torch.sin(phase_t)
    cosp = torch.cos(phase_t)

    sin_az_t = torch.sin(az_t)
    cos_az_t = torch.cos(az_t)

    sin_el_t = torch.sin(el_t)
    cos_el_t = torch.cos(el_t)
    if has_aod_targets:
        sin_aod_az_t = torch.sin(aod_az_t)
        cos_aod_az_t = torch.cos(aod_az_t)
        sin_aod_el_t = torch.sin(aod_el_t)
        cos_aod_el_t = torch.cos(aod_el_t)
    
    # Mask for valid paths
    # Mask for valid paths

    # print(f"padding mask: {path_padding_mask[0]}")


    if path_padding_mask is not None:
        # path_padding_mask is (B, T_path); targets are paths_out so (B, T_path-1, 5)
        mask = path_padding_mask[:, 1:]
    else:
        mask = (delay_t != pad_value)

    # Optional: weight by (1/2)**n for time step n (earlier steps weighted more)
    if time_step_weighted:
        T = delay_pred.shape[1]
        time_weights = (0.75 ** torch.arange(T, device=delay_pred.device, dtype=delay_pred.dtype)).unsqueeze(0)  # (1, T)
        mask_float = mask.float()
        denom = (time_weights * mask_float).sum().clamp(min=1e-8)

        def weighted_mean(sq_err):
            return ((sq_err * time_weights * mask_float).sum() / denom)

        loss_delay = weighted_mean((delay_pred - delay_t) ** 2)
        loss_power = weighted_mean((power_pred - power_t) ** 2)
        loss_sin = weighted_mean((phase_sin_pred - sinp) ** 2)
        loss_cos = weighted_mean((phase_cos_pred - cosp) ** 2)
        loss_phase = (loss_sin + loss_cos) / 2

        loss_az_sin = weighted_mean((az_sin_pred - sin_az_t) ** 2)
        loss_az_cos = weighted_mean((az_cos_pred - cos_az_t) ** 2)
        loss_az = (loss_az_sin + loss_az_cos) / 2

        loss_el_sin = weighted_mean((el_sin_pred - sin_el_t) ** 2)
        loss_el_cos = weighted_mean((el_cos_pred - cos_el_t) ** 2)
        loss_el = (loss_el_sin + loss_el_cos) / 2

        if has_aod_targets:
            loss_aod_az_sin = weighted_mean((aod_az_sin_pred - sin_aod_az_t) ** 2)
            loss_aod_az_cos = weighted_mean((aod_az_cos_pred - cos_aod_az_t) ** 2)
            loss_aod_az = (loss_aod_az_sin + loss_aod_az_cos) / 2

            loss_aod_el_sin = weighted_mean((aod_el_sin_pred - sin_aod_el_t) ** 2)
            loss_aod_el_cos = weighted_mean((aod_el_cos_pred - cos_aod_el_t) ** 2)
            loss_aod_el = (loss_aod_el_sin + loss_aod_el_cos) / 2
        else:
            loss_aod_az = torch.tensor(0.0, device=delay_pred.device)
            loss_aod_el = torch.tensor(0.0, device=delay_pred.device)
    else:
        # Existing losses (uniform over time)
        loss_delay = ((delay_pred - delay_t)**2)[mask].mean()
        loss_power = ((power_pred - power_t)**2)[mask].mean()
        loss_sin = ((phase_sin_pred - sinp)**2)[mask].mean()
        loss_cos = ((phase_cos_pred - cosp)**2)[mask].mean()
        loss_phase = (loss_sin + loss_cos) / 2              

        # AoA losses
        loss_az_sin = ((az_sin_pred - sin_az_t)**2)[mask].mean()
        loss_az_cos = ((az_cos_pred - cos_az_t)**2)[mask].mean()
        loss_az = (loss_az_sin + loss_az_cos) / 2               

        loss_el_sin = ((el_sin_pred - sin_el_t)**2)[mask].mean()
        loss_el_cos = ((el_cos_pred - cos_el_t)**2)[mask].mean()
        loss_el = (loss_el_sin + loss_el_cos) / 2

        if has_aod_targets:
            loss_aod_az_sin = ((aod_az_sin_pred - sin_aod_az_t)**2)[mask].mean()
            loss_aod_az_cos = ((aod_az_cos_pred - cos_aod_az_t)**2)[mask].mean()
            loss_aod_az = (loss_aod_az_sin + loss_aod_az_cos) / 2

            loss_aod_el_sin = ((aod_el_sin_pred - sin_aod_el_t)**2)[mask].mean()
            loss_aod_el_cos = ((aod_el_cos_pred - cos_aod_el_t)**2)[mask].mean()
            loss_aod_el = (loss_aod_el_sin + loss_aod_el_cos) / 2
        else:
            loss_aod_az = torch.tensor(0.0, device=delay_pred.device)
            loss_aod_el = torch.tensor(0.0, device=delay_pred.device)

    loss_path_length = ((path_length_targets - path_length_predict)**2).mean() * 0.0
    
    # NEW: Multi-label interaction loss
    # Mask: valid interactions (not -1)
    interaction_mask = (interaction_targets[:, :, 0] != -1)  # (B, T)
    
    if interaction_mask.any():
        # Binary cross-entropy for multi-label classification
        valid_logits = interaction_logits[interaction_mask]  # (N, 4)
        valid_targets = interaction_targets[interaction_mask]  # (N, 4)
        
        loss_interaction = F.binary_cross_entropy_with_logits(
            valid_logits,
            valid_targets,
            reduction='mean'
        )
    else:
        loss_interaction = torch.tensor(0.0, device=delay_pred.device)
    
    total_loss = (loss_delay + loss_power + loss_phase + loss_az + loss_el + loss_aod_az + loss_aod_el +
                  loss_path_length + interaction_weight * loss_interaction)
    channel_loss = 0
    if finetune == "channel_estimation":
        if ChannelParameters is None:
            raise RuntimeError("channel-estimation dependencies are not bundled with the standalone fine-tuner")
        params = ChannelParameters()
        delay_secs = delay_t/ 1e6
        if path_padding_mask is not None:
            mask = ~path_padding_mask[:, 1:]  # True = padding (invert: mask True = invalid)
        else:
            mask = delay_secs == (pad_value / 1e6)
        power_t = power_t.masked_fill(mask, 0)
        phase_degs = torch.rad2deg(phase_t)
        power_linear = 10**( (power_t/0.01)/10)
        power_linear = power_linear.masked_fill(mask, torch.nan)
        default_dopplers = torch.zeros_like(power_linear)
        array_response = compute_single_array_response_torch(params.bs_antenna,  az_t, el_t)

       
        gt_channel = generate_MIMO_channel_torch(array_response, power_linear, delay_secs, phase_degs, default_dopplers, ofdm_params= params.ofdm, freq_domain=params.freq_domain )
        # print("gt_channel", gt_channel[0])
        ###############
        # delay_pred = delay_t
        # power_pred = power_t
        # phase_pred = phase_t
        # az_pred = az_t
        # el_pred = el_t

        ###############
        delay_pred_secs = delay_pred/ 1e6
        power_pred = power_pred.masked_fill(mask, 0)
        # Clamp power (in 0.01*dB) to prevent 10^(x) overflow: typical range ~[-120, 0] dB = [-12000, 0]
        power_pred_clamped = power_pred.clamp(-15000.0, 500.0)
        power_linear_pred = 10**( (power_pred_clamped/0.01)/10)
        power_linear_pred = power_linear_pred.masked_fill(mask, torch.nan)
        default_dopplers = torch.zeros_like(power_linear_pred)
        phase_pred = torch.rad2deg(phase_pred)

        array_response_pred = compute_single_array_response_torch(params.bs_antenna,  az_pred, el_pred)



        pred_channel = generate_MIMO_channel_torch(array_response_pred, power_linear_pred, delay_pred_secs, phase_pred, default_dopplers, ofdm_params= params.ofdm, freq_domain=params.freq_domain )

        # NMSE: normalized by ||gt_channel||^2 (scale-invariant)
        # Scale channels to avoid tiny denominator / overflow (raw values are ~1e-6)
        scale = 1e6
        gt_scaled = gt_channel * scale
        pred_scaled = pred_channel * scale
        mse = ((gt_scaled.real - pred_scaled.real) ** 2 + (gt_scaled.imag - pred_scaled.imag) ** 2).mean()
        gt_norm_sq = (gt_scaled.real ** 2 + gt_scaled.imag ** 2).mean()
        # Clamp denominator to avoid explosion when gt is very weak
        # channel_loss = mse / (gt_norm_sq.clamp(min=1e-6) + 1e-10)
        channel_loss = mse

 
        # Clamp loss to prevent channel term from exploding and dominating total loss
        # channel_loss = channel_loss.clamp(max=100.0)
        total_loss += 0.01 * channel_loss
        # az_t = az_t.masked_fill(mask, 0)
        # el_t = el_t.masked_fill(mask, 0)

        # ch_loss = np.linalg.norm(channel_pred - gt_channel)**2
    # total_loss = (loss_delay + 
    #              + interaction_weight * loss_interaction)
     
    if has_aod_targets:
        return (total_loss, loss_delay, loss_power, loss_phase,
            loss_az, loss_el, loss_aod_az, loss_aod_el, loss_path_length, loss_interaction, channel_loss)

    return (total_loss, loss_delay, loss_power, loss_phase,
        loss_az, loss_el, loss_path_length, loss_interaction, channel_loss)


def compute_stop_metrics(path_count, targets, pad_value=0):
    """

    Args:

    """

    rmse = np.sqrt(mean_squared_error(path_count.cpu().numpy(), targets.squeeze().cpu().numpy()))
    
    return rmse 


def show_example(model, val_loader, sample_index=0, k=25, plot=True, pad_value = 500):
    model.eval()
    prompts, paths, path_lengths,interactions = next(iter(val_loader))

    prompts = prompts.cuda()
    paths = paths.cuda()

    pred_paths, path_lengths_pred,inter_str_pred= generate_paths(model, prompts[sample_index])

    pred = pred_paths  # (T,3)
    gt = paths[sample_index][1:, :3]  # Extract only 3D components (T,3)

    valid = (gt[:,0] != pad_value)
    gt = gt[valid]

    print("\n--- Ground Truth Length {} ".format(len(gt)))

    print("\n--- Model Predict Length (first {} paths) ---".format(path_lengths_pred.item()))


    print(gt[:k])
    print(pred[:k])

    if plot:
        T = min(len(gt), len(pred))
        # print("len_path", len(pred), "actual = ", T)
       
        pred = pred[:T]
        gt = gt[:T]
        

        fig, axs = plt.subplots(3,1, figsize=(10,12))

        axs[0].plot(gt[:,0].cpu(), label="GT Delay", marker='o')
        axs[0].plot(pred[:,0].cpu(), label="Pred Delay", marker='x')
        axs[0].set_title("Path Delay (µs)")
        axs[0].legend()

        axs[1].plot(gt[:,1].cpu()*0.01, label="GT Power", marker='o')
        axs[1].plot(pred[:,1].cpu()*0.01, label="Pred Power", marker='x')
        axs[1].set_title("Path Power dB")
        axs[1].legend()

        axs[2].plot(gt[:,2].cpu()/(np.pi/180), label="GT Phase", marker='o')
        axs[2].plot(pred[:,2].cpu()/(np.pi/180), label="Pred Phase", marker='x')
        axs[2].set_title("Path Phase (degrees)")

        axs[2].legend()

        plt.tight_layout()
        plt.show()


def evaluate_generation(model, val_loader, n_samples=3):
    model.eval()
    for i, (prompts, paths) in enumerate(val_loader):
        if i >= n_samples:
            break
        pred, path_lengths_pred = generate_paths(model, prompts[0])  # autoregressive generation
        print(f"path lengths pred: {path_lengths_pred[0]}")
        print(f"\nSample {i}")
        print("GT paths (first 5):")
        print(paths[0][:5])
        print("Predicted paths (first 5):")
        print(pred[0][:5])

# %%
def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# %%
def load_best_checkpoint(model, checkpoint_path="checkpoints2/best_model_checkpoint.pth"):
    """
    Load the best model checkpoint saved during training.
    
    Args:
        model: The model instance to load the checkpoint into
        checkpoint_path: Path to the checkpoint file
    
    Returns:
        epoch: Epoch at which best checkpoint was saved
        best_val_loss: Best validation loss achieved
    """
    if not os.path.exists(checkpoint_path):
        print(f"Warning: Checkpoint not found at {checkpoint_path}")
        return None, None
    
    checkpoint = torch.load(checkpoint_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    epoch = checkpoint['epoch']
    best_avg_val_loss = checkpoint['best_val_loss']
    
    print(f"✓ Loaded best checkpoint from epoch {epoch} (val_loss: {best_avg_val_loss:.4f})")
    return epoch, best_avg_val_loss





def nmse(y_true, y_pred):
    """
    Calculate the Normalized Mean Squared Error (NMSE) between true and predicted values.

    Args:
        y_true (array-like): Ground truth values.
        y_pred (array-like): Predicted values.

    Returns:
        float: The NMSE value, computed as the mean squared error divided by the mean
               squared magnitude of the true values.
    """

    return np.mean(np.abs(y_true - y_pred)**2) / np.mean(np.abs(y_true)**2)

def pow2db(nmse):
    """
    Convert a Normalized Mean Squared Error (NMSE) value to decibels (dB).

    Args:
        nmse (float): The NMSE value to convert.

    Returns:
        float: The NMSE value in decibels, calculated as 10 * log10(nmse).
    """
    return 10 * np.log10(nmse)


def compute_channel_nmse( predicted_channels, gt_channels):
    
    # pred_delay = pred[:, 0]/ 1e6
    # pred_power = pred[:, 1]/0.01
    # pred_power = 10**(pred_power/10)
    # pred_phase = pred[:, 2]


    # gt_delay = gt[:, 0]/ 1e6
    # gt_power = gt[:, 1]/0.01
    # gt_power = 10**(gt_power/10)
    # gt_phase = gt[:, 2]
    # predicted_channels = mycomputer.compute_channels(pred_power,pred_delay, pred_phase, kwargs=None )
    # gt_channels = mycomputer.compute_channels(gt_power,gt_delay, gt_phase, kwargs=None )

    return pow2db(nmse(predicted_channels, gt_channels))

# ChannelParameters()
# _ = dataset._compute_channels(ch_params)

class MyChannelComputer:

    def _compute_single_array_response(self, ant_params: Dict, theta: np.ndarray, 
                                        phi: np.ndarray) -> np.ndarray:
        """Internal method to compute array response for a single antenna array.
        
        Args:
            ant_params: Antenna parameters dictionary
            theta: Elevation angles array
            phi: Azimuth angles array
            
        Returns:
            Array response matrix
        """
        # Use attribute access for antenna parameters
        kd = 2 * np.pi * ant_params.spacing
        ant_ind = ant_indices(ant_params[c.PARAMSET_ANT_SHAPE]) # tuple complications..
       
        return array_response_batch(ant_ind=ant_ind, theta=theta, phi=phi, kd=kd)


    def set_channel_params(self, params: Optional[ChannelParameters] = None) -> None:
        """Set channel generation parameters.
        
        Args:
            params: Channel generation parameters. If None, uses default parameters.
        """
        if params is None:
            params = ChannelParameters()
            
        # params.validate(dataset.n_ue)
        
        # Create a deep copy of the parameters to ensure isolation
        # old_params = (super().__getitem__(c.CH_PARAMS_PARAM_NAME) 
        #               if c.CH_PARAMS_PARAM_NAME in super().keys() else None)
        old_params = None
        self.ch_params = params.deepcopy()
        
        # If rotation has changed, clear rotated angles cache
        if old_params is not None:
            old_bs_rot = old_params.bs_antenna[c.PARAMSET_ANT_ROTATION]
            old_ue_rot = old_params.ue_antenna[c.PARAMSET_ANT_ROTATION]
            new_bs_rot = params.bs_antenna[c.PARAMSET_ANT_ROTATION]
            new_ue_rot = params.ue_antenna[c.PARAMSET_ANT_ROTATION]
            if not np.array_equal(old_bs_rot, new_bs_rot) or not np.array_equal(old_ue_rot, new_ue_rot):
                self._clear_cache_rotated_angles()
        
        return params
    def _compute_array_response_product(self, aod_az=None, aod_el=None) -> np.ndarray:
        """Internal method to compute product of TX and RX array responses.
        args:
        aod_az , aod_el (Num_ue x path_length) in radians

        Returns:
            Array response product matrix

        """
        # Get antenna parameters from channel parameters
        tx_ant_params = self.ch_params.bs_antenna # base case is 8x1
        rx_ant_params = self.ch_params.ue_antenna # base case is 1x1
        

        array_response_TX = self._compute_single_array_response(
            tx_ant_params, aod_az, aod_el)
            


        return array_response_TX[:, None, :, :]
        return array_response_RX[:, :, None, :] * array_response_TX[:, None, :, :]
    

    def compute_channels(self, _power_linear_ant_gain, delay, phase, aod_az=None, aod_el=None, params: Optional[ChannelParameters] = None, use_doppler = False, **kwargs) -> np.ndarray:
        """Compute MIMO channel matrices for all users.
        
        This is the main public method for computing channel matrices. It handles all the
        necessary preprocessing steps including:
        - Antenna pattern application
        - Field of view filtering
        - Array response computation
        - OFDM processing (if enabled)
        
        The computed channel will be cached and accessible as dataset.channel
        or dataset['channel'] after this call.
        
        Args:
            params: Channel generation parameters. If None, uses default parameters.
                    See ChannelParameters class for details.
            **kwargs: Additional keyword arguments to pass to ChannelParameters constructor
                    if params is None. Ignored if params is provided. 
                    If provided, overrides existing channel parameters (e.g. set_channel_params).
            
        Returns:
            numpy.ndarray: MIMO channel matrix with shape [n_users, n_rx_ant, n_tx_ant, n_subcarriers]
                        if freq_domain=True, otherwise [n_users, n_rx_ant, n_tx_ant, n_paths]
        """
        if params is None:
            if kwargs:
                params = ChannelParameters(**kwargs)
            else:
                params = self.ch_params if self.ch_params is not None else ChannelParameters()

        self.set_channel_params(params)

        # np.random.seed(1001)
        
        # Compute array response product
        array_response_product = self._compute_array_response_product(aod_az, aod_el)
        
        n_paths_to_gen = params.num_paths
        
        # Whether to enable the doppler shift per path in the channel
        n_paths = np.min((n_paths_to_gen, delay.shape[-1]))
        default_doppler = np.zeros((delay.shape[0], n_paths))
        # use_doppler = self.hasattr('doppler')

        if params[c.PARAMSET_DOPPLER_EN] and not use_doppler:
            all_obj_vel = np.array([obj.vel for obj in self.scene.objects])
            # Enable doppler if any velocity component is non-zero
            use_doppler = self.tx_vel.any() or self.rx_vel.any() or all_obj_vel.any()
            if not use_doppler:
                print("No doppler in channel generation because all velocities are zero")

        dopplers = self.doppler[..., :n_paths] if use_doppler else default_doppler

        channel = _generate_MIMO_channel(
            array_response_product=array_response_product[..., :n_paths],
            powers=_power_linear_ant_gain[..., :n_paths],
            delays=delay[..., :n_paths],
            phases=phase[..., :n_paths],
            dopplers=dopplers,
            ofdm_params=params.ofdm,
            freq_domain=params.freq_domain,
        )

        # self[c.CHANNEL_PARAM_NAME] = channel  # Cache the result

        return channel
    





def compute_single_array_response_torch(ant_params: Dict, theta: torch.Tensor, 
                                        phi: torch.Tensor) -> torch.Tensor:
        """PyTorch version of the single array response calculator."""
        # Calculate kd (wavenumber * spacing)
        kd = 2 * torch.pi * ant_params['spacing']
        
        # Determine device from input tensors
        device = theta.device
        
        # Generate antenna indices
        # Assuming PARAMSET_ANT_SHAPE is a key like 'ant_shape' returning (Mx, My)
        ant_shape = ant_params[c.PARAMSET_ANT_SHAPE]
        ant_ind = ant_indices_torch(ant_shape, device=device)
       
        return array_response_batch_torch(ant_ind=ant_ind, theta=theta, phi=phi, kd=kd)



def ant_indices_torch(panel_size: Tuple[int, int], device="cuda") -> torch.Tensor:
    """Generate antenna element indices for a rectangular panel in PyTorch."""
    Mx, My = panel_size
    # Create coordinate grid for y and z (assuming x is constant 0 for a planar array)
    # Using torch.meshgrid for a cleaner implementation than tile/repeat
    y_coords = torch.arange(Mx, device=device)
    z_coords = torch.arange(My, device=device)
    
    # meshgrid creates the 2D panel structure
    Y, Z = torch.meshgrid(y_coords, z_coords, indexing='ij')
    X = torch.zeros_like(Y)
    
    # Flatten and stack to get (N, 3)
    return torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=1).float()

def _array_response_phase_torch(theta: torch.Tensor, phi: torch.Tensor, kd: float) -> torch.Tensor:
    """Calculate the phase components of the array response in PyTorch."""
    # Ensure complex type for the imaginary unit multiplication
    gamma_x = 1j * kd * torch.sin(theta) * torch.cos(phi)
    gamma_y = 1j * kd * torch.sin(theta) * torch.sin(phi)
    gamma_z = 1j * kd * torch.cos(theta)
    
    return torch.stack([gamma_x, gamma_y, gamma_z], dim=-1)

def array_response_batch_torch(ant_ind: torch.Tensor, theta: torch.Tensor, phi: torch.Tensor, kd: float) -> torch.Tensor:
    """Calculate vectorized array response vectors in PyTorch."""
    batch_size, n_paths = theta.shape
    n_ant = ant_ind.shape[0]
    device = theta.device
    
    # 1. Handle NaNs with a mask
    valid_mask = ~torch.isnan(theta) # [batch_size, n_paths]
    
    # 2. Compute phases for valid entries
    # theta[valid_mask] flattens the tensor to (n_valid_paths,)
    gamma = _array_response_phase_torch(theta[valid_mask], phi[valid_mask], kd) # [n_valid_paths, 3]
    
    # 3. Initialize complex output tensor
    # Note: Use complex64 or complex128 depending on your precision needs
    result = torch.zeros((batch_size, n_ant, n_paths), dtype=torch.complex64, device=device)
    
    # 4. Get indices of valid paths to map back later
    # nonzero(as_tuple=True) is the PyTorch equivalent of np.nonzero
    batch_idx, path_idx = torch.nonzero(valid_mask, as_tuple=True)
    
    # 5. Compute responses: exp(ant_ind @ gamma.T)
    # Using torch.matmul for the matrix product
    # result: [n_ant, n_valid_paths]
    # print(ant_ind[0], gamma.T [0])
    # valid_responses = torch.exp(torch.matmul(ant_ind, gamma.T))
    # Cast ant_ind to match gamma's complex dtype
    valid_responses = torch.exp(torch.matmul(ant_ind.to(gamma.dtype), gamma.T))
    
    # 6. Scatter valid responses back into the batch structure
    # We transpose valid_responses to [n_valid_paths, n_ant] to fit the indexing
    result[batch_idx, :, path_idx] = valid_responses.T
    
    return result




def get_dataset_statistics(dataloader_obj):
    stats = {}
    df = dataloader_obj.dataset_filtered
    
    # 1. User Locations (rx_pos)
    # Shape is (N, 3)
    rx_positions = np.array(df['rx_pos'])
    stats['rx_pos'] = {
        'mean': np.mean(rx_positions, axis=0),
        'std':  np.std(rx_positions, axis=0),
        'min':  np.min(rx_positions, axis=0),
        'max':  np.max(rx_positions, axis=0)
    }

    # 2. Path Features (Delay, Power, etc.)
    # These are lists of lists/arrays, so we flatten them while ignoring NaNs
    path_keys = ["delay", "power", "phase", "aoa_az", "aoa_el", "aod_az", "aod_el"]
    
    for k in path_keys:
        # Flatten all paths across all users and remove NaNs
        flat_data = np.concatenate([np.array(v).flatten() for v in df[k]])
        valid_data = flat_data[~np.isnan(flat_data)]
        
        # Apply the same scaling as your __getitem__ to see "actual" input ranges
        if k == "delay": valid_data = valid_data * 1e6
        elif k == "power": valid_data = valid_data * 0.01
        elif k in ["phase", "aoa_az", "aoa_el", "aod_az", "aod_el"]: valid_data = valid_data * (np.pi/180)

        stats[k] = {
            'mean': np.mean(valid_data),
            'std':  np.std(valid_data),
            'min':  np.min(valid_data),
            'max':  np.max(valid_data)
        }
    
    return stats





############Beam Prediction Things############
def make_dft_codebook(B=8, dtype=np.complex64):
    params = ChannelParameters()

    az_t = np.linspace(-np.pi, np.pi, B, endpoint=False, dtype=np.float32)
    el_t = np.linspace(-np.pi, np.pi, B, endpoint=False, dtype=np.float32)
    az_new = []
    el_new = []
    for az in az_t:
        for el in el_t:
            az_new.append(az)
            el_new.append(el)
    az_new = torch.tensor(az_new).unsqueeze(1)
    el_new = torch.tensor(el_new).unsqueeze(1)
    array_response = compute_single_array_response_torch(params.bs_antenna,  az_new, el_new)

    return array_response.squeeze(2).T ## Tx x (B**2) 
    
def compute_beam_label_from_channel(H, S):
    """
    H: np.array shape (Nt, K)  dtype complex
    S: np.array shape (Nt, B)  dtype complex (codebook)
    returns: best_beam_index (int), Prx array (B,)
    """
    # Compute Y = S^H * H  -> shape (B, K)
    # Using conjugate transpose of S
    Y = np.conj(S.T) @ H   # (B, K)
    Prx = torch.sum(torch.abs(Y)**2, dim=2)  # (B,)
    best = torch.argmax(Prx, dim=1)
    return best, Prx
############Beam Prediction Things############


## augmentation things
def wrap_angles(t):
    # wrap to [-pi, pi]
    return torch.atan2(torch.sin(t), torch.cos(t))
def add_noise_to_paths(
    paths: torch.Tensor,
    valid_mask,
    p_noise: float = 0.1,
    token_dropout: float = 0.0,
    noise_params: dict = None,
    device=None,
):
    """
    Add noise to path tokens (in-place-safe: returns a new tensor).
    paths: (B, T, F) with F = [delay, power, phase, aoa_az, aoa_el, aod_az, aod_el]
    valid_mask: (B, T) True = valid position (not padding)
    p_noise: probability a valid token's features get perturbed
    noise_params: dict. Supports two styles:
      (1) Per-parameter mean/std: "delay": {"mean": 0, "std": 0.1}, "power": {"mean": 0, "std": 0.01}, ...
      (2) Legacy: "delay_frac", "power_db_std", "phase_deg_std", "aoa_az_std", "aoa_deg_std", "aod_az_std", "aod_el_std"
    """
    if device is None:
        device = paths.device

    if noise_params is None:
        noise_params = {}

    B, T, F = paths.shape
    out = paths.clone().to(device)

    coin = torch.rand((B, T), device=device)
    perturb_mask = (coin < p_noise) & valid_mask
    replace_mask = perturb_mask

    def _get_delay_noise():
        if "delay" in noise_params:
            m = noise_params["delay"].get("mean", 0.0)
            s = noise_params["delay"].get("std", 0.0)
            return m + torch.randn((B, T), device=device) * s
        valid_delays = out[:, :, 0][valid_mask]
        std_delay = 1.0
        if valid_delays.numel() > 0:
            std_delay = valid_delays.std(unbiased=False).item() or 1.0
        frac = noise_params.get("delay_frac", 0.5)
        return torch.randn((B, T), device=device) * (std_delay * frac)

    def _get_power_noise():
        if "power" in noise_params:
            m = noise_params["power"].get("mean", 0.0)
            s = noise_params["power"].get("std", 0.0)
            return m + torch.randn((B, T), device=device) * s
        std_db = noise_params.get("power_db_std", 1.0)
        return torch.randn((B, T), device=device) * (0.01 * std_db)

    def _get_phase_noise():
        if "phase" in noise_params:
            m_rad = noise_params["phase"].get("mean", 0.0)
            s_rad = noise_params["phase"].get("std", 0.0)
            return m_rad + torch.randn((B, T), device=device) * s_rad
        deg_std = noise_params.get("phase_deg_std", 8.0)
        return torch.randn((B, T), device=device) * (np.deg2rad(deg_std))

    def _get_angle_noise(key, default_deg_std=5.0):
        if key in noise_params:
            m_rad = noise_params[key].get("mean", 0.0)
            s_rad = noise_params[key].get("std", 0.0)
            return m_rad + torch.randn((B, T), device=device) * s_rad
        legacy_key_map = {
            "aoa_az": "aoa_az_std",
            "aoa_el": "aoa_deg_std",
            "aod_az": "aod_az_std",
            "aod_el": "aod_el_std",
        }
        deg_std = noise_params.get(legacy_key_map.get(key, key), default_deg_std)
        return torch.randn((B, T), device=device) * (np.deg2rad(deg_std))

    out[:, :, 0] = torch.where(replace_mask, out[:, :, 0] + _get_delay_noise(), out[:, :, 0])
    out[:, :, 1] = torch.where(replace_mask, out[:, :, 1] + _get_power_noise(), out[:, :, 1])
    phase_noise_rad = _get_phase_noise()
    out[:, :, 2] = torch.where(replace_mask, wrap_angles(out[:, :, 2] + phase_noise_rad), out[:, :, 2])
    aoa_az_rad = _get_angle_noise("aoa_az", 5.0)
    out[:, :, 3] = torch.where(replace_mask, wrap_angles(out[:, :, 3] + aoa_az_rad), out[:, :, 3])
    aoa_el_rad = _get_angle_noise("aoa_el", 2.0)
    out[:, :, 4] = torch.where(replace_mask, wrap_angles(out[:, :, 4] + aoa_el_rad), out[:, :, 4])
    if F > 5:
        aod_az_rad = _get_angle_noise("aod_az", 5.0)
        out[:, :, 5] = torch.where(replace_mask, wrap_angles(out[:, :, 5] + aod_az_rad), out[:, :, 5])
    if F > 6:
        aod_el_rad = _get_angle_noise("aod_el", 2.0)
        out[:, :, 6] = torch.where(replace_mask, wrap_angles(out[:, :, 6] + aod_el_rad), out[:, :, 6])

    return out
